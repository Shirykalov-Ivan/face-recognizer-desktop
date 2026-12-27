import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from face_app.core import add_employee, delete_employee, employees, open_db, search_faces

# Fixed unversioned schema, independent of production migrations.
LEGACY = """
CREATE TABLE employees (
    id INTEGER PRIMARY KEY, full_name TEXT, search_name TEXT, created_at TEXT);
CREATE TABLE reference_photos (
    id INTEGER PRIMARY KEY, employee_id INTEGER REFERENCES employees(id),
    path TEXT, embedding BLOB, created_at TEXT);
CREATE TABLE photos (
    id INTEGER PRIMARY KEY, path TEXT UNIQUE, size INTEGER, mtime_ns INTEGER, indexed_at TEXT, error TEXT);
CREATE TABLE faces (
    id INTEGER PRIMARY KEY, photo_id INTEGER REFERENCES photos(id),
    x INTEGER, y INTEGER, w INTEGER, h INTEGER, embedding BLOB, employee_id INTEGER REFERENCES employees(id),
    score REAL, status TEXT, active INTEGER, created_at TEXT);
CREATE INDEX idx_refs_employee ON reference_photos(employee_id);
INSERT INTO employees VALUES (17, 'Пётр', 'петр', '2025-01-01');
INSERT INTO reference_photos VALUES (9,17,'ref.jpg',x'12345678','2025-01-01');
INSERT INTO photos VALUES (8,'group.jpg',125,456,'2025-01-01',NULL);
INSERT INTO faces VALUES (20,8,1,1,20,20,x'12345678',17,NULL,'confirmed',1,'2025-01-01');
INSERT INTO faces VALUES (21,8,1,1,20,20,x'87654321',17,NULL,'confirmed',0,'2024-01-01');
"""


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "index.sqlite3"

    def test_legacy_index_is_upgraded_once_without_losing_links(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(LEGACY)
        for _ in range(2):
            with closing(open_db(self.path)) as db:
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(employees(db, "пётр")[0]["ref_count"], 1)
                self.assertEqual([r["id"] for r in search_faces(db, 17)], [20])
                self.assertEqual(db.execute("SELECT COUNT(*) FROM faces").fetchone()[0], 1)
                ref = db.execute("SELECT id,embedding FROM reference_photos").fetchone()
                self.assertEqual(tuple(ref), (9, bytes.fromhex("12345678")))
        with closing(open_db(self.path)) as db:
            delete_employee(db, 17)
            self.assertGreater(add_employee(db, "Пётр"), 17)

    def test_failed_upgrade_rolls_back_original_tables(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(LEGACY + "UPDATE faces SET employee_id=999;")
        with self.assertRaises(sqlite3.IntegrityError):
            open_db(self.path)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT id FROM employees").fetchone()[0], 17)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM faces").fetchone()[0], 2)
            self.assertFalse(
                db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'legacy_%'").fetchall()
            )

    def test_stale_id_cannot_delete_new_person(self):
        with closing(open_db(self.path)) as first, closing(open_db(self.path)) as second:
            old = add_employee(first, "Первая карточка")
            delete_employee(first, old)
            new = add_employee(first, "Вторая карточка")
            self.assertGreater(new, old)
            with self.assertRaisesRegex(ValueError, "не найден"):
                delete_employee(second, old)
            self.assertEqual([r["id"] for r in employees(first)], [new])

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_database_and_journals_are_private(self):
        self.path.touch()
        self.path.chmod(0o644)
        with closing(open_db(self.path)) as db:
            add_employee(db, "Карточка")
            for file in self.path.parent.glob("index.sqlite3*"):
                self.assertEqual(file.stat().st_mode & 0o077, 0)
