"""Archive roots and operations on their indexes. Originals are always read-only."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

MODES = {
    "watch": "При изменениях",
    "manual": "Вручную",
    "startup": "При запуске",
    "interval": "По интервалу",
    "connect": "При подключении",
}


def storages(db):
    return db.execute("""SELECT s.*, datetime(s.last_scan,'localtime') AS local_scan, COUNT(p.id) AS indexed FROM storages s
        LEFT JOIN photos p ON p.storage_id=s.id AND p.error IS NULL
        GROUP BY s.id ORDER BY s.id""").fetchall()


def storage(db, storage_id):
    row = db.execute("SELECT * FROM storages WHERE id=?", (storage_id,)).fetchone()
    if not row:
        raise ValueError("Хранилище не найдено.")
    return row


def _check_root(db, folder, exclude=None):
    root = Path(folder).resolve()
    if not root.is_dir():
        raise ValueError("Укажите существующую папку с фотографиями.")
    for row in db.execute("SELECT id,root FROM storages"):
        other = Path(row["root"])
        if row["id"] != exclude and (root.is_relative_to(other) or other.is_relative_to(root)):
            raise ValueError(f"Папка уже подключена или пересекается с хранилищем «{other}».")
    return root


def add_storage(db: sqlite3.Connection, folder: Path) -> int:
    with db:
        db.execute("BEGIN IMMEDIATE")
        root = _check_root(db, folder)
        key = db.execute("INSERT INTO storages(root) VALUES (?)", (str(root),)).lastrowid
        # Older indexes recorded individual paths but never the user's chosen root.
        legacy = db.execute("SELECT id,path FROM photos WHERE storage_id IS NULL").fetchall()
        for row in legacy:
            path = Path(row["path"])
            if path.is_relative_to(root):
                db.execute(
                    "UPDATE photos SET storage_id=?,relative_path=? WHERE id=?",
                    (key, str(path.relative_to(root)), row["id"]),
                )
        return key


def configure_storage(db, key, *, enabled, mode, minutes):
    if mode not in MODES or not 1 <= minutes <= 1440:
        raise ValueError("Проверьте режим и интервал индексации.")
    with db:
        storage(db, key)
        db.execute("UPDATE storages SET enabled=?,mode=?,minutes=? WHERE id=?", (enabled, mode, minutes, key))


def remove_storage(db, key):
    with db:
        db.execute("DELETE FROM faces WHERE photo_id IN (SELECT id FROM photos WHERE storage_id=?)", (key,))
        db.execute("DELETE FROM photos WHERE storage_id=?", (key,))
        db.execute("DELETE FROM storages WHERE id=?", (key,))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relocate_storage(db, key, folder, cancelled=None):
    """Verify before committing any new paths. Never attach decisions by filename alone."""
    old = Path(storage(db, key)["root"])
    root = _check_root(db, folder, key)
    if root == old:
        return
    updates = []
    for photo in db.execute("SELECT * FROM photos WHERE storage_id=?", (key,)):
        if cancelled and cancelled():
            raise ValueError("Перенос отменён.")
        path = root / photo["relative_path"]
        if not path.resolve().is_relative_to(root):
            raise ValueError("Файл находится за пределами выбранной папки.")
        mtime = photo["mtime_ns"]
        if photo["sha256"] and photo["error"] != "missing":
            stat = path.stat()
            if stat.st_size != photo["size"] or digest(path) != photo["sha256"]:
                raise ValueError(f"Содержимое файла не совпадает. Путь не изменён.\n{path}")
            if stat.st_mtime_ns != path.stat().st_mtime_ns:
                raise ValueError(f"Файл изменился во время проверки.\n{path}")
            mtime = stat.st_mtime_ns
        elif (
            not photo["sha256"]
            and db.execute("SELECT 1 FROM faces WHERE photo_id=?", (photo["id"],)).fetchone()
        ):
            raise ValueError("Сначала проиндексируйте исходную папку для проверки старых снимков.")
        updates.append((str(path), mtime, photo["id"]))
    if cancelled and cancelled():
        raise ValueError("Перенос отменён.")
    with db:
        db.executemany("UPDATE photos SET path=?,mtime_ns=? WHERE id=?", updates)
        db.execute("UPDATE storages SET root=? WHERE id=?", (str(root), key))
