import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from face_app.core import add_employee, open_db, review_face, scan_archive, search_faces, unreviewed_faces
from face_app.monitor import Schedule
from face_app.storage import (
    add_storage,
    configure_storage,
    relocate_storage,
    remove_storage,
    storage,
    storages,
)


class StorageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / "index.sqlite3"
        self.db = open_db(self.path)
        self.addCleanup(self.db.close)
        self.employee = add_employee(self.db, "Иван Петров")
        self.first = self.root / "2025"
        self.second = self.root / "2026"
        for folder in (self.first, self.second):
            (folder / "июнь").mkdir(parents=True)
            (folder / "июнь" / "group.JPG").write_bytes(folder.name.encode())
            (folder / "skip.pdf").write_bytes(b"skip")
        self.engine = Mock()
        self.engine.extract.return_value = [((1, 2, 30, 40), np.array([1.0, 0.0]))]

    def index(self, folder):
        key = add_storage(self.db, folder)
        self.assertEqual(scan_archive(self.db, self.engine, folder)["indexed"], 1)
        review_face(self.db, unreviewed_faces(self.db)[0]["id"], self.employee)
        return key

    def test_isolation_reopen_filter_disable_and_remove(self):
        a = self.index(self.first)
        b = self.index(self.second)
        configure_storage(self.db, a, enabled=False, mode="interval", minutes=31)
        with closing(open_db(self.path)) as db:
            self.assertEqual([r["indexed"] for r in storages(db)], [1, 1])
            self.assertEqual(storage(db, a)["minutes"], 31)
            self.assertEqual(storage(db, a)["mode"], "interval")
            self.assertTrue(storage(db, b)["last_scan"])
            self.assertEqual(len(search_faces(db, self.employee, [a, b])), 2)
            self.assertEqual(len(search_faces(db, self.employee, [b])), 1)
            with self.assertRaises(ValueError):
                scan_archive(db, self.engine, self.first)
            configure_storage(db, a, enabled=True, mode="manual", minutes=31)
            self.assertEqual(scan_archive(db, self.engine, self.first)["skipped"], 1)
            self.assertEqual(self.engine.extract.call_count, 2)
            remove_storage(db, a)
            self.assertEqual(len(search_faces(db, self.employee)), 1)
            self.assertEqual(search_faces(db, self.employee, [a]), [])
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertTrue((self.first / "июнь" / "group.JPG").exists())

    def test_overlapping_roots_are_refused_in_both_directions(self):
        add_storage(self.db, self.first)
        for folder in (self.first, self.first / "июнь", self.root):
            with self.assertRaises(ValueError):
                add_storage(self.db, folder)
        self.assertEqual(len(storages(self.db)), 1)

    def test_relocation_verifies_contents_and_preserves_reviews_and_ids(self):
        key = self.index(self.first)
        face = search_faces(self.db, self.employee)[0]
        moved = self.first.rename(self.root / "новая папка")
        with self.assertRaises(ValueError):
            relocate_storage(self.db, key, self.second)
        self.assertEqual(storage(self.db, key)["root"], str(self.first))
        self.assertEqual(search_faces(self.db, self.employee)[0]["path"], face["path"])
        photo = moved / "июнь" / "group.JPG"
        os.utime(photo, (1234567890, 1234567890))
        relocate_storage(self.db, key, moved)
        self.assertEqual(scan_archive(self.db, self.engine, moved)["skipped"], 1)
        row = search_faces(self.db, self.employee, [key])[0]
        self.assertEqual((row["path"], row["id"], row["status"]), (str(photo), face["id"], "confirmed"))
        self.engine.extract.assert_called_once()

    def test_offline_or_partial_walk_keeps_review(self):
        key = self.index(self.first)
        with patch("face_app.core.os.walk", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                scan_archive(self.db, self.engine, self.first)
        self.first.rename(self.root / "offline")
        with self.assertRaises(ValueError):
            scan_archive(self.db, self.engine, self.first)
        self.assertEqual(len(search_faces(self.db, self.employee, [key])), 1)

    def test_v1_archive_adopted_only_when_chosen(self):
        path = self.root / "legacy.sqlite3"
        photo = self.first / "июнь" / "group.JPG"
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE employees(id INTEGER PRIMARY KEY, full_name TEXT);
                CREATE TABLE reference_photos(id INTEGER PRIMARY KEY);
                CREATE TABLE photos(id INTEGER PRIMARY KEY, path TEXT UNIQUE, size INTEGER,
                                    mtime_ns INTEGER, error TEXT, indexed_at TEXT);
                CREATE TABLE faces(id INTEGER PRIMARY KEY, photo_id INTEGER, employee_id INTEGER,
                    x INTEGER,y INTEGER,w INTEGER,h INTEGER,status TEXT,active INTEGER,score REAL);
                INSERT INTO faces VALUES(10,4,7,0,0,32,32,'confirmed',1,NULL);
                PRAGMA user_version=1;
            """)
            db.execute(
                "INSERT INTO photos(id,path,size,mtime_ns) VALUES(4,?,?,?)",
                (str(photo), photo.stat().st_size, photo.stat().st_mtime_ns),
            )
            db.commit()
        with closing(open_db(path)) as db:
            self.assertEqual(storages(db), [])
            self.assertEqual(search_faces(db, 7)[0]["id"], 10)
            key = add_storage(db, self.first)
            self.assertEqual(scan_archive(db, self.engine, self.first)["skipped"], 1)
            self.engine.extract.assert_not_called()
            self.assertEqual(search_faces(db, 7, [key])[0]["id"], 10)
            self.assertTrue(db.execute("SELECT sha256 FROM photos").fetchone()[0])

    def test_automatic_scan_defers_files_that_are_still_growing(self):
        photo = self.first / "июнь" / "group.JPG"
        with patch("face_app.core.time.sleep", side_effect=lambda _: photo.write_bytes(b"more data")):
            stats = scan_archive(self.db, self.engine, self.first, automatic=True)
        self.assertEqual(stats["errors"], 1)
        self.engine.extract.assert_not_called()
        self.assertEqual(scan_archive(self.db, self.engine, self.first)["indexed"], 1)


class ScheduleTests(unittest.TestCase):
    def test_modes_reconnect_deadlines_and_queue_deduplication(self):
        schedule = Schedule()
        rows = [
            dict(id=i, mode=m, minutes=2, enabled=True, last_scan="2025-01-01")
            for i, m in enumerate(("manual", "startup", "watch", "interval", "connect"))
        ]
        with patch("face_app.monitor.monotonic", return_value=1):
            for row in rows:
                schedule.observe(row, True, 100)
                schedule.observe(row, True, 100)
        self.assertEqual(list(schedule.pending), [1, 2, 4])
        schedule.pending.clear()
        with patch("face_app.monitor.monotonic", return_value=121):
            for row in rows:
                schedule.observe(row, True, 101)
            self.assertEqual(list(schedule.pending), [2, 3])
            schedule.observe(rows[4], False, None)
            schedule.observe(rows[4], True, None)
            self.assertEqual(list(schedule.pending), [2, 3, 4])
            schedule.reset(2)
            schedule.observe(dict(rows[2], enabled=False), True, 105)
            schedule.observe(dict(rows[2], last_scan=None), True, 105)
            self.assertEqual(list(schedule.pending), [3, 4])
