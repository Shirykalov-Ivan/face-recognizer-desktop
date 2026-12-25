import tempfile
import unittest
from pathlib import Path

import numpy as np

from face_app.core import (
    add_employee,
    best_match,
    delete_employee,
    employees,
    feature_bytes,
    match_prepared,
    matcher,
    normalize_name,
    open_db,
    rematch_unreviewed,
    return_to_review,
    review_face,
    reviewed_faces,
    scan_archive,
    search_faces,
    unreviewed_faces,
)


class FakeEngine:
    def extract(self, path):
        if path.name == "bad.jpg":
            raise ValueError("Повреждённое фото")
        return [
            ((10, 20, 40, 50), np.array([1.0, 0.0], dtype=np.float32)),
            ((60, 20, 40, 50), np.array([0.0, 1.0], dtype=np.float32)),
        ]


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = open_db(self.root / "index.sqlite3")

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_names_and_matching(self):
        employee_id = add_employee(self.db, "Иванов  Иван Ёжович")
        self.assertEqual(normalize_name(" ЁЖОВИЧ  "), "ежович")
        self.assertEqual(employees(self.db, "ежович иванов")[0]["id"], employee_id)
        self.assertEqual(
            best_match(np.array([1.0, 0.0]), [(employee_id, np.array([1.0, 0.0]))]), (employee_id, 1.0)
        )
        prepared = matcher([(employee_id, np.array([1.0, 0.0], dtype=np.float32))])
        self.assertEqual(match_prepared(np.array([1.0, 0.0], dtype=np.float32), prepared), (employee_id, 1.0))

    def test_scan_group_incremental_review_and_rematch(self):
        folder = self.root / "photos"
        folder.mkdir()
        (folder / "group.jpg").write_bytes(b"fake image")
        (folder / "bad.jpg").write_bytes(b"bad")
        employee_id = add_employee(self.db, "Иванов Иван")
        self.db.execute(
            "INSERT INTO reference_photos(employee_id,path,embedding) VALUES (?,?,?)",
            (employee_id, "ref.jpg", feature_bytes(np.array([1.0, 0.0]))),
        )
        self.db.commit()
        first = scan_archive(self.db, FakeEngine(), folder)
        self.assertEqual((first["indexed"], first["faces"], first["errors"]), (1, 2, 1))
        matches = search_faces(self.db, employee_id)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["status"], "suggested")
        review_face(self.db, matches[0]["id"], employee_id)
        rematch_unreviewed(self.db)
        self.assertEqual(search_faces(self.db, employee_id)[0]["status"], "confirmed")
        second = scan_archive(self.db, FakeEngine(), folder)
        self.assertEqual((second["indexed"], second["skipped"], second["errors"]), (0, 1, 1))
        self.assertEqual(len(search_faces(self.db, employee_id)), 1)

    def test_delete_employee_keeps_photos_and_removes_linked_faces(self):
        photo = self.root / "group.jpg"
        photo.write_bytes(b"archive photo stays here")
        employee_id = add_employee(self.db, "Иванов Иван")
        self.db.execute(
            "INSERT INTO reference_photos(employee_id,path,embedding) VALUES (?,?,?)",
            (employee_id, "reference.jpg", feature_bytes(np.array([1.0, 0.0]))),
        )
        photo_id = self.db.execute(
            "INSERT INTO photos(path,size,mtime_ns) VALUES (?,?,?)",
            (str(photo), photo.stat().st_size, photo.stat().st_mtime_ns),
        ).lastrowid
        self.db.execute(
            """INSERT INTO faces(photo_id,x,y,w,h,embedding,employee_id,score,status)
                        VALUES (?,?,?,?,?,?,?,?,?)""",
            (photo_id, 1, 2, 3, 4, feature_bytes(np.array([1.0, 0.0])), employee_id, 0.9, "confirmed"),
        )
        self.db.commit()
        delete_employee(self.db, employee_id)
        self.assertEqual(employees(self.db), [])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM reference_photos").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM photos").fetchone()[0], 1)
        self.assertEqual(
            self.db.execute("SELECT error FROM photos").fetchone()[0], "reindex_after_employee_delete"
        )
        self.assertEqual(photo.read_bytes(), b"archive photo stays here")
        rescan = scan_archive(self.db, FakeEngine(), self.root)
        self.assertEqual(rescan["indexed"], 1)
        self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM faces WHERE employee_id IS NOT NULL").fetchone()[0], 0
        )

    def test_rejected_and_confirmed_faces_can_be_reconsidered_without_rescan(self):
        folder = self.root / "archive"
        folder.mkdir()
        photo = folder / "group.jpg"
        photo.write_bytes(b"fake group image stays unchanged")
        first_person = add_employee(self.db, "Иванов Иван")
        second_person = add_employee(self.db, "Петров Пётр")
        self.db.execute(
            "INSERT INTO reference_photos(employee_id,path,embedding) VALUES (?,?,?)",
            (first_person, "ref.jpg", feature_bytes(np.array([1.0, 0.0]))),
        )
        self.db.commit()
        self.assertEqual(scan_archive(self.db, FakeEngine(), folder)["faces"], 2)
        faces = self.db.execute("SELECT id FROM faces ORDER BY id").fetchall()
        confirmed_id, rejected_id = (row["id"] for row in faces)
        review_face(self.db, confirmed_id, first_person)
        review_face(self.db, rejected_id, None)
        self.assertEqual({row["status"] for row in reviewed_faces(self.db)}, {"confirmed", "rejected"})
        self.assertEqual(scan_archive(self.db, FakeEngine(), folder)["skipped"], 1)

        return_to_review(self.db, rejected_id)
        self.assertIn(rejected_id, [row["id"] for row in unreviewed_faces(self.db)])
        review_face(self.db, rejected_id, second_person)
        self.assertEqual(len(search_faces(self.db, second_person)), 1)

        return_to_review(self.db, confirmed_id)
        self.assertEqual(search_faces(self.db, first_person), [])
        review_face(self.db, confirmed_id, second_person)
        self.assertEqual(len(search_faces(self.db, second_person)), 2)
        self.assertEqual(photo.read_bytes(), b"fake group image stays unchanged")


if __name__ == "__main__":
    unittest.main()
