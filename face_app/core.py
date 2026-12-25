from __future__ import annotations

import sqlite3
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".pgm"}
DETECTOR_NAME = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_NAME = "face_recognition_sface_2021dec.onnx"
SUGGESTION_THRESHOLD = 0.40
REINDEX_AFTER_DELETE = "reindex_after_employee_delete"


def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.create_function("normalize_name", 1, normalize_name, deterministic=True)
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS employees (
            id INTEGER PRIMARY KEY, full_name TEXT NOT NULL,
            search_name TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS reference_photos (
            id INTEGER PRIMARY KEY, employee_id INTEGER NOT NULL REFERENCES employees(id),
            path TEXT NOT NULL, embedding BLOB NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS photos (
            id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE,
            size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
            indexed_at TEXT DEFAULT CURRENT_TIMESTAMP, error TEXT
        );
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY, photo_id INTEGER NOT NULL REFERENCES photos(id),
            x INTEGER NOT NULL, y INTEGER NOT NULL, w INTEGER NOT NULL, h INTEGER NOT NULL,
            embedding BLOB NOT NULL, employee_id INTEGER REFERENCES employees(id),
            score REAL, status TEXT NOT NULL DEFAULT 'unknown', active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_faces_employee ON faces(employee_id, active, status);
        CREATE INDEX IF NOT EXISTS idx_faces_photo ON faces(photo_id, active);
        CREATE INDEX IF NOT EXISTS idx_pending ON faces(status, score DESC, id)
            WHERE active=1 AND status IN ('suggested','unknown');
        CREATE INDEX IF NOT EXISTS idx_reviewed ON faces(id DESC)
            WHERE active=1 AND status IN ('confirmed','rejected');
        CREATE INDEX IF NOT EXISTS idx_refs_employee ON reference_photos(employee_id);
        CREATE INDEX IF NOT EXISTS idx_employees_search ON employees(search_name);
    """)
    return db


def normalize_name(name: str) -> str:
    return " ".join(name.casefold().replace("ё", "е").split())


def add_employee(db: sqlite3.Connection, name: str) -> int:
    name = " ".join(name.split())
    if len(name) < 3:
        raise ValueError("Введите имя и фамилию или полное ФИО.")
    with db:
        cur = db.execute(
            "INSERT INTO employees(full_name, search_name) VALUES (?, ?)", (name, normalize_name(name))
        )
    return int(cur.lastrowid)


def delete_employee(db: sqlite3.Connection, employee_id: int) -> None:
    """Remove a person's card and linked face data, preserving image files."""
    with db:
        row = db.execute("SELECT id FROM employees WHERE id=?", (employee_id,)).fetchone()
        if row is None:
            raise ValueError("Сотрудник не найден.")
        db.execute(
            """UPDATE photos SET error=?
                      WHERE error IS NULL AND id IN (
                          SELECT photo_id FROM faces WHERE employee_id=? AND active=1
                      )""",
            (REINDEX_AFTER_DELETE, employee_id),
        )
        db.execute("DELETE FROM faces WHERE employee_id=?", (employee_id,))
        db.execute("DELETE FROM reference_photos WHERE employee_id=?", (employee_id,))
        db.execute("DELETE FROM employees WHERE id=?", (employee_id,))


def employees(db: sqlite3.Connection, query: str = "") -> list[sqlite3.Row]:
    words = normalize_name(query).split()
    rows = db.execute("""SELECT id, full_name, search_name,
                          (SELECT COUNT(*) FROM reference_photos WHERE employee_id=employees.id) AS ref_count
                          FROM employees ORDER BY full_name, id""")
    return [r for r in rows if all(w in r["search_name"] for w in words)]


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


class FaceEngine:
    def __init__(self, model_dir: Path):
        detector = model_dir / DETECTOR_NAME
        recognizer = model_dir / RECOGNIZER_NAME
        missing = [p.name for p in (detector, recognizer) if not p.is_file()]
        if missing:
            raise FileNotFoundError("Нет файлов моделей: " + ", ".join(missing))
        self.detector = cv2.FaceDetectorYN.create(str(detector), "", (320, 320), 0.7, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer), "")

    def extract(self, path: Path) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
        image = read_image(path)
        height, width = image.shape[:2]
        # Cap unusually large originals while retaining sufficient detail for groups.
        scale = min(1.0, 2400 / max(height, width))
        work = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
        wh, ww = work.shape[:2]
        self.detector.setInputSize((ww, wh))
        _, detected = self.detector.detect(work)
        result = []
        if detected is None:
            return result
        for face in detected:
            x, y, w, h = (int(round(v / scale)) for v in face[:4])
            if w < 20 or h < 20:
                continue
            aligned = self.recognizer.alignCrop(work, face)
            feature = self.recognizer.feature(aligned).astype(np.float32).reshape(-1)
            norm = float(np.linalg.norm(feature))
            if norm == 0:
                continue
            result.append(((max(0, x), max(0, y), w, h), feature / norm))
        return result


def feature_bytes(feature: np.ndarray) -> bytes:
    return np.asarray(feature, dtype=np.float32).tobytes()


def feature_array(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float32)


def references(db: sqlite3.Connection) -> list[tuple[int, np.ndarray]]:
    return [
        (int(r["employee_id"]), feature_array(r["embedding"]))
        for r in db.execute("SELECT employee_id, embedding FROM reference_photos ORDER BY id")
    ]


def best_match(feature: np.ndarray, refs: list[tuple[int, np.ndarray]]) -> tuple[int | None, float | None]:
    return match_prepared(feature, matcher([(i, ref) for i, ref in refs if ref.shape == feature.shape]))


def matcher(refs: list[tuple[int, np.ndarray]]):
    """Prepare one matrix operation per detected face instead of Python loops."""
    if not refs:
        return None
    dimensions = refs[0][1].shape
    valid = [(employee_id, feature) for employee_id, feature in refs if feature.shape == dimensions]
    if not valid:
        return None
    ids = np.array([employee_id for employee_id, _ in valid], dtype=np.int64)
    matrix = np.stack([feature for _, feature in valid]).astype(np.float32)
    return ids, matrix


def match_prepared(feature: np.ndarray, prepared) -> tuple[int | None, float | None]:
    if prepared is None:
        return None, None
    ids, matrix = prepared
    if feature.shape != (matrix.shape[1],):
        return None, None
    scores = matrix @ feature
    index = int(np.argmax(scores))
    return int(ids[index]), float(scores[index])


def _suggestion(employee_id, score):
    if score is not None and score >= SUGGESTION_THRESHOLD:
        return employee_id, score, "suggested"
    return None, score, "unknown"


def _rematch(db: sqlite3.Connection) -> None:
    """Run inside the same transaction as the reference change."""
    prepared = matcher(references(db))
    if prepared is None:
        db.execute("""UPDATE faces SET employee_id=NULL, score=NULL, status='unknown'
                      WHERE active=1 AND status IN ('suggested','unknown') AND score IS NOT NULL""")
        return

    # Page by immutable ID: changing a score moves a row in the review index.
    last_id = 0
    while True:
        rows = db.execute(
            """SELECT id, embedding, employee_id, score, status FROM faces
                             WHERE id>? AND active=1 AND status IN ('unknown','suggested')
                             ORDER BY id LIMIT 256""",
            (last_id,),
        ).fetchall()
        if not rows:
            return
        last_id = rows[-1]["id"]
        changes = []
        for row in rows:
            match = match_prepared(feature_array(row["embedding"]), prepared)
            result = _suggestion(*match)
            if result != (row["employee_id"], row["score"], row["status"]):
                changes.append((*result, row["id"]))
        db.executemany("UPDATE faces SET employee_id=?, score=?, status=? WHERE id=?", changes)


def rematch_unreviewed(db: sqlite3.Connection) -> None:
    with db:
        _rematch(db)


def employee_references(db: sqlite3.Connection, employee_id: int) -> list[sqlite3.Row]:
    return db.execute(
        """SELECT id, path FROM reference_photos
                         WHERE employee_id=? ORDER BY id""",
        (employee_id,),
    ).fetchall()


def add_reference(db: sqlite3.Connection, engine: FaceEngine, employee_id: int, path: Path) -> None:
    path = path.resolve()
    faces = engine.extract(path)
    if len(faces) != 1:
        raise ValueError(f"На эталоне должно быть ровно одно лицо. Обнаружено лиц — {len(faces)}.")
    embedding = feature_bytes(faces[0][1])
    with db:
        cur = db.execute(
            """INSERT INTO reference_photos(employee_id, path, embedding)
                            SELECT ?, ?, ? WHERE NOT EXISTS (
                                SELECT 1 FROM reference_photos WHERE path=? OR embedding=?
                            )""",
            (employee_id, str(path), embedding, str(path), embedding),
        )
        if not cur.rowcount:
            raise ValueError("Этот снимок уже есть в эталонах. Удалите прежнюю запись перед заменой.")
        _rematch(db)


def delete_reference(db: sqlite3.Connection, reference_id: int) -> None:
    with db:
        cur = db.execute("DELETE FROM reference_photos WHERE id=?", (reference_id,))
        if not cur.rowcount:
            raise ValueError("Эталон не найден.")
        _rematch(db)


def _replace_faces(db, photo_id, found, prepared, preserve_reviews):
    # Deleting a card invalidates only its own faces on an unchanged photo.
    retained = set()
    if preserve_reviews:
        retained = {
            tuple(row)
            for row in db.execute(
                """SELECT x,y,w,h FROM faces WHERE photo_id=? AND active=1
               AND status IN ('confirmed','rejected')""",
                (photo_id,),
            )
        }
        db.execute(
            """UPDATE faces SET active=0 WHERE photo_id=? AND active=1
                      AND status IN ('suggested','unknown')""",
            (photo_id,),
        )
    else:
        db.execute("UPDATE faces SET active=0 WHERE photo_id=? AND active=1", (photo_id,))
    for box, feature in found:
        if box in retained:
            continue
        result = _suggestion(*match_prepared(feature, prepared))
        db.execute(
            """INSERT INTO faces(photo_id,x,y,w,h,embedding,employee_id,score,status)
                      VALUES (?,?,?,?,?,?,?,?,?)""",
            (photo_id, *box, feature_bytes(feature), *result),
        )


def _record_error(db, path, stat, exc):
    size, mtime = (stat.st_size, stat.st_mtime_ns) if stat else (0, 0)
    with db:
        db.execute(
            """INSERT INTO photos(path,size,mtime_ns,error) VALUES (?,?,?,?)
                      ON CONFLICT(path) DO UPDATE SET error=excluded.error""",
            (str(path), size, mtime, str(exc)[:500] or type(exc).__name__),
        )
        db.execute(
            """UPDATE faces SET active=0 WHERE active=1 AND
                      photo_id=(SELECT id FROM photos WHERE path=?)""",
            (str(path),),
        )


def scan_archive(
    db: sqlite3.Connection, engine: FaceEngine, root: Path, progress=None, cancelled=None
) -> dict[str, int]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("Папка архива не найдена.")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
    stats = {"total": len(paths), "indexed": 0, "skipped": 0, "errors": 0, "faces": 0}
    prepared = stamp = None
    for number, path in enumerate(paths, 1):
        if cancelled and cancelled():
            break
        stat = None
        try:
            stat = path.stat()
            old = db.execute(
                "SELECT id, size, mtime_ns, error FROM photos WHERE path=?", (str(path),)
            ).fetchone()
            unchanged = old is not None and (old["size"], old["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns)
            if unchanged and not old["error"]:
                stats["skipped"] += 1
                continue
            found = engine.extract(path)
            with db:
                if not db.in_transaction:
                    db.execute("BEGIN IMMEDIATE")
                # Other connections change data_version. A progress callback may
                # change references on this connection between two photos.
                version = db.execute("PRAGMA data_version").fetchone()[0]
                if stamp != (version, db.total_changes):
                    prepared = matcher(references(db))
                if old:
                    photo_id = old["id"]
                    db.execute(
                        """UPDATE photos SET size=?, mtime_ns=?, indexed_at=CURRENT_TIMESTAMP,
                                  error=NULL WHERE id=?""",
                        (stat.st_size, stat.st_mtime_ns, photo_id),
                    )
                else:
                    photo_id = db.execute(
                        "INSERT INTO photos(path,size,mtime_ns) VALUES (?,?,?)",
                        (str(path), stat.st_size, stat.st_mtime_ns),
                    ).lastrowid
                preserve_reviews = unchanged and old["error"] == REINDEX_AFTER_DELETE
                _replace_faces(db, photo_id, found, prepared, preserve_reviews)
                stamp = (version, db.total_changes)
            stats["indexed"] += 1
            stats["faces"] += len(found)
        except (OSError, ValueError, cv2.error) as exc:
            stats["errors"] += 1
            _record_error(db, path, stat, exc)
        finally:
            if progress:
                progress(number, len(paths), str(path))
    return stats


def search_faces(db: sqlite3.Connection, employee_id: int) -> list[sqlite3.Row]:
    return db.execute(
        """SELECT f.id, f.x, f.y, f.w, f.h,
        CASE WHEN f.status='suggested' THEN f.score END AS score, f.status, p.path
        FROM faces f JOIN photos p ON p.id=f.photo_id
        WHERE f.active=1 AND f.employee_id=? AND f.status IN ('confirmed','suggested')
        AND (p.error IS NULL OR p.error=?)
        ORDER BY f.status, p.path, f.id""",
        (employee_id, REINDEX_AFTER_DELETE),
    ).fetchall()


def review_face(db: sqlite3.Connection, face_id: int, employee_id: int | None) -> None:
    with db:
        cur = db.execute(
            """UPDATE faces SET employee_id=?, score=NULL, status=?
                            WHERE id=? AND active=1""",
            (employee_id, "confirmed" if employee_id else "rejected", face_id),
        )
        if cur.rowcount != 1:
            raise ValueError("Лицо не найдено в актуальном индексе.")


def return_to_review(db: sqlite3.Connection, face_id: int) -> None:
    """Make a completed decision pending again without re-reading the photo."""
    with db:
        cur = db.execute(
            """UPDATE faces SET employee_id=NULL, score=NULL, status='unknown'
                            WHERE id=? AND active=1 AND status IN ('confirmed','rejected')""",
            (face_id,),
        )
        if cur.rowcount != 1:
            raise ValueError("Обработанное лицо не найдено в актуальном индексе.")


def _review_rows(db, processed, limit, query, offset):
    sql = """SELECT f.id, f.x, f.y, f.w, f.h, f.employee_id, f.status,
                    CASE WHEN f.status='suggested' THEN f.score END AS score,
                    p.path, e.full_name
             FROM faces f JOIN photos p ON p.id=f.photo_id
             LEFT JOIN employees e ON e.id=f.employee_id
             WHERE f.active=1 AND (p.error IS NULL OR p.error=?)"""
    args = [REINDEX_AFTER_DELETE]
    if processed:
        sql += " AND f.status IN ('confirmed','rejected')"
        order = " ORDER BY f.id DESC"
    else:
        sql += " AND f.status IN ('suggested','unknown')"
        order = " ORDER BY f.status, f.score DESC, f.id"
    for word in normalize_name(query).split():
        sql += " AND (instr(e.search_name, ?) OR instr(normalize_name(p.path), ?))"
        args.extend((word, word))
    return db.execute(
        sql + order + " LIMIT ? OFFSET ?", (*args, limit if limit is not None else -1, offset)
    ).fetchall()


def unreviewed_faces(
    db: sqlite3.Connection, limit: int | None = 200, *, query: str = "", offset: int = 0
) -> list[sqlite3.Row]:
    return _review_rows(db, False, limit, query, offset)


def reviewed_faces(
    db: sqlite3.Connection, limit: int | None = None, *, query: str = "", offset: int = 0
) -> list[sqlite3.Row]:
    return _review_rows(db, True, limit, query, offset)
