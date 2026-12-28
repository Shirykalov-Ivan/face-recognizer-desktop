from __future__ import annotations

import os
import sqlite3
import time
from os import fstat
from pathlib import Path
from stat import S_ISREG

import cv2
import numpy as np

from . import MAX_IMAGE_PIXELS
from .database import normalize_name
from .database import open_db as open_db
from .storage import add_storage, digest

MAX_IMAGE_BYTES = 128 * 1024 * 1024
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".pgm"}
DETECTOR_NAME = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_NAME = "face_recognition_sface_2021dec.onnx"
SUGGESTION_THRESHOLD = 0.40
REINDEX_AFTER_DELETE = "reindex_after_employee_delete"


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
    with path.open("rb") as stream:
        size = fstat(stream.fileno()).st_size
        if size > MAX_IMAGE_BYTES:
            raise ValueError(f"Файл превышает лимит {MAX_IMAGE_BYTES // (1024 * 1024)} МиБ.")
        data = np.fromfile(stream, dtype=np.uint8, count=size)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
        raise ValueError("Слишком большое разрешение изображения.")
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
            "DELETE FROM faces WHERE photo_id=? AND status IN ('suggested','unknown')",
            (photo_id,),
        )
    else:
        db.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
    for box, feature in found:
        if box in retained:
            continue
        result = _suggestion(*match_prepared(feature, prepared))
        db.execute(
            """INSERT INTO faces(photo_id,x,y,w,h,embedding,employee_id,score,status)
                      VALUES (?,?,?,?,?,?,?,?,?)""",
            (photo_id, *box, feature_bytes(feature), *result),
        )


def _record_error(db, path, stat, exc, key, relative):
    # Keep successful metadata and decisions until we can verify the original again.
    size, mtime = (stat.st_size, stat.st_mtime_ns) if stat else (0, 0)
    with db:
        db.execute(
            """INSERT INTO photos(path,size,mtime_ns,error,storage_id,relative_path) VALUES (?,?,?,?,?,?)
                      ON CONFLICT(path) DO UPDATE SET error=excluded.error""",
            (str(path), size, mtime, str(exc)[:500] or type(exc).__name__, key, relative),
        )


def _hide_missing(db, key, paths, cancelled):
    missing = []
    for row in db.execute(
        "SELECT id,path FROM photos WHERE storage_id=? AND (error IS NULL OR error=?)",
        (key, REINDEX_AFTER_DELETE),
    ):
        if cancelled and cancelled():
            return
        if Path(row["path"]) not in paths:
            missing.append((row["id"],))
    with db:
        db.executemany("UPDATE photos SET error='missing' WHERE id=?", missing)
        db.execute("UPDATE storages SET last_scan=CURRENT_TIMESTAMP WHERE id=?", (key,))


def archive_snapshot(root, cancelled=None):
    """Propagate directory errors so a partial listing cannot hide an entire subtree."""
    files = {}

    def fail(exc):
        raise exc

    for folder, dirs, names in os.walk(root, onerror=fail):
        if cancelled and cancelled():
            return None
        base = Path(folder)
        dirs[:] = [
            d
            for d in dirs
            if not (base / d).is_symlink() and (os.name != "nt" or (base / d).resolve().is_relative_to(root))
        ]
        for name in names:
            if cancelled and cancelled():
                return None
            path = base / name
            if path.suffix.lower() not in IMAGE_SUFFIXES or path.is_symlink():
                continue
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            if S_ISREG(stat.st_mode):
                files[path] = (stat.st_size, stat.st_mtime_ns)
    return files


def _same_file(stat, size, mtime_ns):
    return S_ISREG(stat.st_mode) and (stat.st_size, stat.st_mtime_ns) == (size, mtime_ns)


def require_current_photo(row) -> Path:
    path = Path(row["path"])
    try:
        stat = path.stat()
    except OSError as exc:
        raise ValueError(f"Исходное фото недоступно. Проверьте путь и обновите индекс.\n{path}") from exc
    if not _same_file(stat, row["size"], row["mtime_ns"]):
        raise ValueError("Фотография изменилась. Запустите индексацию заново.")
    return path


def scan_archive(
    db: sqlite3.Connection,
    engine: FaceEngine,
    root: Path,
    progress=None,
    cancelled=None,
    *,
    automatic=False,
    observed=None,
    storage_id=None,
) -> dict[str, int]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("Папка архива не найдена.")
    row = db.execute("SELECT id,enabled FROM storages WHERE root=?", (str(root),)).fetchone()
    if storage_id is not None and (not row or row["id"] != storage_id):
        raise ValueError("Путь к хранилищу изменился. Проверьте подключение.")
    if row and not row["enabled"]:
        raise ValueError("Хранилище отключено.")
    key = row["id"] if row else add_storage(db, root)
    snapshot = archive_snapshot(root, cancelled)
    if snapshot is None:
        return {"total": 0, "indexed": 0, "skipped": 0, "errors": 0, "faces": 0}
    if observed:
        observed(snapshot)
    paths = sorted(snapshot)
    if automatic and paths:
        # All files get a settling period together, not a sleep per photo.
        time.sleep(1)
    stats = {"total": len(paths), "indexed": 0, "skipped": 0, "errors": 0, "faces": 0}
    prepared = stamp = None
    for number, path in enumerate(paths, 1):
        if cancelled and cancelled():
            break
        stat = None
        try:
            stat = path.stat()
            if automatic and not _same_file(stat, *snapshot[path]):
                raise ValueError("Файл ещё копируется.")
            old = db.execute(
                "SELECT id,size,mtime_ns,error,sha256 FROM photos WHERE storage_id=? AND relative_path=?",
                (key, str(path.relative_to(root))),
            ).fetchone()
            unchanged = old is not None and _same_file(stat, old["size"], old["mtime_ns"])
            if stat.st_size > MAX_IMAGE_BYTES:
                raise ValueError("Файл превышает лимит размера.")
            if unchanged and not old["error"] and old["sha256"]:
                stats["skipped"] += 1
                continue
            checksum = digest(path)
            if old and old["sha256"]:
                unchanged = checksum == old["sha256"]
            if unchanged and not old["error"]:
                if not _same_file(path.stat(), stat.st_size, stat.st_mtime_ns):
                    raise ValueError("Файл изменился во время проверки.")
                with db:
                    db.execute(
                        "UPDATE photos SET sha256=?,mtime_ns=? WHERE id=?",
                        (checksum, stat.st_mtime_ns, old["id"]),
                    )
                stats["skipped"] += 1
                continue
            found = engine.extract(path)
            if not _same_file(path.stat(), stat.st_size, stat.st_mtime_ns):
                raise ValueError("Файл изменился во время индексации.")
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
                                  error=NULL,sha256=? WHERE id=?""",
                        (stat.st_size, stat.st_mtime_ns, checksum, photo_id),
                    )
                else:
                    photo_id = db.execute(
                        """INSERT INTO photos(path,size,mtime_ns,storage_id,relative_path,sha256)
                           VALUES (?,?,?,?,?,?)""",
                        (
                            str(path),
                            stat.st_size,
                            stat.st_mtime_ns,
                            key,
                            str(path.relative_to(root)),
                            checksum,
                        ),
                    ).lastrowid
                _replace_faces(db, photo_id, found, prepared, preserve_reviews=unchanged)
                stamp = (version, db.total_changes)
            stats["indexed"] += 1
            stats["faces"] += len(found)
        except (OSError, ValueError, cv2.error) as exc:
            stats["errors"] += 1
            _record_error(db, path, stat, exc, key, str(path.relative_to(root)))
        finally:
            if progress:
                progress(number, len(paths), str(path))
    else:
        if not (cancelled and cancelled()) and root.is_dir():
            _hide_missing(db, key, snapshot, cancelled)
    return stats


def search_faces(db: sqlite3.Connection, employee_id: int, storage_ids=None) -> list[sqlite3.Row]:
    scope = ""
    args = [employee_id, REINDEX_AFTER_DELETE]
    if storage_ids is not None:
        if not storage_ids:
            return []
        scope = " AND p.storage_id IN (" + ",".join("?" for _ in storage_ids) + ")"
        args.extend(storage_ids)
    return db.execute(
        """SELECT f.id, f.x, f.y, f.w, f.h,
        CASE WHEN f.status='suggested' THEN f.score END AS score, f.status, p.path, p.size, p.mtime_ns
        FROM faces f JOIN photos p ON p.id=f.photo_id
        WHERE f.active=1 AND f.employee_id=? AND f.status IN ('confirmed','suggested')
        AND (p.error IS NULL OR p.error=?)
        """
        + scope
        + " ORDER BY f.status, p.path, f.id",
        args,
    ).fetchall()


def _check_review_target(db, face_id):
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")
    row = db.execute(
        """SELECT p.path, p.size, p.mtime_ns FROM faces f JOIN photos p ON p.id=f.photo_id
           WHERE f.id=? AND f.active=1 AND (p.error IS NULL OR p.error=?)""",
        (face_id, REINDEX_AFTER_DELETE),
    ).fetchone()
    if row is None:
        raise ValueError("Лицо не найдено в актуальном индексе.")
    require_current_photo(row)


def review_face(db: sqlite3.Connection, face_id: int, employee_id: int | None) -> None:
    with db:
        _check_review_target(db, face_id)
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
        _check_review_target(db, face_id)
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
                    p.path, p.size, p.mtime_ns, e.full_name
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
