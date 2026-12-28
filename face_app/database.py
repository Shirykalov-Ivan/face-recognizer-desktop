"""SQLite schema and transactional upgrade of the original unversioned index."""

from __future__ import annotations

import os
import sqlite3
from contextlib import suppress
from pathlib import Path

SCHEMA_VERSION = 2

_TABLES = {
    "employees": """CREATE TABLE employees (
        id INTEGER PRIMARY KEY AUTOINCREMENT, full_name TEXT NOT NULL,
        search_name TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )""",
    "reference_photos": """CREATE TABLE reference_photos (
        id INTEGER PRIMARY KEY AUTOINCREMENT, employee_id INTEGER NOT NULL REFERENCES employees(id),
        path TEXT NOT NULL, embedding BLOB NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )""",
    "photos": """CREATE TABLE photos (
        id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL UNIQUE,
        size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
        indexed_at TEXT DEFAULT CURRENT_TIMESTAMP, error TEXT
    )""",
    "faces": """CREATE TABLE faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT, photo_id INTEGER NOT NULL REFERENCES photos(id),
        x INTEGER NOT NULL, y INTEGER NOT NULL, w INTEGER NOT NULL, h INTEGER NOT NULL,
        embedding BLOB NOT NULL, employee_id INTEGER REFERENCES employees(id),
        score REAL, status TEXT NOT NULL DEFAULT 'unknown', active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )""",
}

_INDEXES = (
    "CREATE INDEX idx_faces_employee ON faces(employee_id, active, status)",
    "CREATE INDEX idx_faces_photo ON faces(photo_id, active)",
    """CREATE INDEX idx_pending ON faces(status, score DESC, id)
        WHERE active=1 AND status IN ('suggested','unknown')""",
    """CREATE INDEX idx_reviewed ON faces(id DESC)
        WHERE active=1 AND status IN ('confirmed','rejected')""",
    "CREATE INDEX idx_refs_employee ON reference_photos(employee_id)",
    "CREATE INDEX idx_employees_search ON employees(search_name)",
)


def normalize_name(name: str) -> str:
    return " ".join(name.casefold().replace("ё", "е").split())


def _upgrade(db: sqlite3.Connection) -> None:
    if db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION:
        return
    with db:
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version not in (0, 1):
            raise ValueError("Эта база создана более новой версией приложения.")
        if version == 0:
            _create_v1(db)
        db.execute("""CREATE TABLE storages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, root TEXT NOT NULL UNIQUE,
            enabled INTEGER NOT NULL DEFAULT 1,
            mode TEXT NOT NULL DEFAULT 'watch'
                CHECK(mode IN ('manual','startup','watch','interval','connect')),
            minutes INTEGER NOT NULL DEFAULT 15 CHECK(minutes BETWEEN 1 AND 1440),
            last_scan TEXT
        )""")
        db.execute("ALTER TABLE photos ADD COLUMN storage_id INTEGER REFERENCES storages(id)")
        db.execute("ALTER TABLE photos ADD COLUMN relative_path TEXT")
        db.execute("ALTER TABLE photos ADD COLUMN sha256 TEXT")
        db.execute("CREATE UNIQUE INDEX idx_storage_photo ON photos(storage_id,relative_path)")
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise sqlite3.IntegrityError("Нарушена целостность базы, обновление отменено.")
        db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")


def _create_v1(db: sqlite3.Connection) -> None:
    existing = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if existing:
        if not existing.issuperset(_TABLES):
            raise ValueError("Неизвестная структура базы. Обновление отменено.")
        for name in _TABLES:
            db.execute(f"ALTER TABLE {name} RENAME TO legacy_{name}")
    for create in _TABLES.values():
        db.execute(create)
    if existing:
        db.execute("INSERT INTO employees SELECT id,full_name,search_name,created_at FROM legacy_employees")
        db.execute("""INSERT INTO reference_photos
                      SELECT id,employee_id,path,embedding,created_at FROM legacy_reference_photos""")
        db.execute("INSERT INTO photos SELECT id,path,size,mtime_ns,indexed_at,error FROM legacy_photos")
        db.execute("""INSERT INTO faces
                      SELECT id,photo_id,x,y,w,h,embedding,employee_id,score,status,active,created_at
                      FROM legacy_faces""")
        # Allocate new IDs above the old high-water mark, including retired faces.
        db.execute("DELETE FROM faces WHERE active=0")
        for name in reversed(_TABLES):
            db.execute(f"DROP TABLE legacy_{name}")
    for create_index in _INDEXES:
        db.execute(create_index)


def _private_files(path: Path) -> None:
    if os.name != "posix":
        return
    with suppress(FileExistsError):
        path.touch(mode=0o600, exist_ok=False)
    for file in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        try:
            mode = file.stat().st_mode
            if mode & 0o077:
                file.chmod(mode & 0o600)
        except FileNotFoundError:
            # Another SQLite connection may have just removed a journal.
            if file == path:
                raise


def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private_files(path)
    db = sqlite3.connect(path)
    try:
        db.row_factory = sqlite3.Row
        db.create_function("normalize_name", 1, normalize_name, deterministic=True)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        _upgrade(db)
        return db
    except Exception:
        db.close()
        raise
