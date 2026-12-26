import hashlib
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from face_app.core import (
    DETECTOR_NAME,
    RECOGNIZER_NAME,
    FaceEngine,
    add_employee,
    add_reference,
    delete_employee,
    delete_reference,
    employee_references,
    open_db,
    read_image,
    return_to_review,
    review_face,
    reviewed_faces,
    scan_archive,
    search_faces,
    unreviewed_faces,
)


class TestEngine:
    def extract(self, path):
        if not path.read_bytes():
            raise ValueError("Unreadable image")
        count = 3 if path.stem == "group" else 1
        return [((10 + 50 * i, 20, 40, 50), np.eye(3, dtype=np.float32)[i]) for i in range(count)]


class IndexTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "архив"
        self.archive.mkdir()
        self.db_path = self.root / "index.sqlite3"
        self.db = open_db(self.db_path)
        self.addCleanup(self.db.close)
        self.first = add_employee(self.db, "Иванов Семён")
        self.second = add_employee(self.db, "Иванов Семён")
        self.engine = TestEngine()
        self.ref = self.root / "ref.jpg"
        self.ref.write_bytes(b"reference")

    def scan(self, **kwargs):
        return scan_archive(self.db, self.engine, self.archive, **kwargs)

    def test_deletion_preserves_other_reviews_only_on_unchanged_files(self):
        group = self.archive / "group.JPG"
        group.write_bytes(b"original")
        self.scan()
        faces = unreviewed_faces(self.db)
        for row, employee in zip(faces, (self.first, self.second, None)):
            review_face(self.db, row["id"], employee)
        delete_employee(self.db, self.first)
        self.assertEqual(len(search_faces(self.db, self.second)), 1)
        self.assertEqual(self.scan()["indexed"], 1)
        self.assertEqual(
            [(r["id"], r["status"]) for r in reviewed_faces(self.db)],
            [(faces[2]["id"], "rejected"), (faces[1]["id"], "confirmed")],
        )
        self.assertEqual(len(unreviewed_faces(self.db)), 1)
        self.assertEqual(self.scan()["skipped"], 1)
        self.assertEqual(group.read_bytes(), b"original")
        delete_employee(self.db, self.second)
        group.write_bytes(b"different photo")
        self.scan()
        self.assertEqual(reviewed_faces(self.db), [])
        self.assertEqual(len(unreviewed_faces(self.db)), 3)

    def test_corruption_hides_old_results_until_recovery(self):
        photo = self.archive / "group.jpg"
        photo.write_bytes(b"valid")
        self.scan()
        stale_id = unreviewed_faces(self.db)[0]["id"]
        review_face(self.db, stale_id, self.first)
        photo.write_bytes(b"")
        self.assertEqual(self.scan()["errors"], 1)
        self.assertEqual(search_faces(self.db, self.first), [])
        self.assertEqual(reviewed_faces(self.db), [])
        self.assertEqual(unreviewed_faces(self.db), [])
        with self.assertRaises(ValueError):
            review_face(self.db, stale_id, self.second)
        photo.write_bytes(b"valid")
        self.assertEqual(self.scan()["faces"], 3)

    def test_temporary_read_error_keeps_other_decisions_after_card_deletion(self):
        (self.archive / "group.jpg").write_bytes(b"original")
        self.scan()
        a, b, c = unreviewed_faces(self.db)
        review_face(self.db, a["id"], self.first)
        review_face(self.db, b["id"], self.second)
        review_face(self.db, c["id"], None)
        delete_employee(self.db, self.first)
        with patch.object(self.engine, "extract", side_effect=OSError("offline")):
            self.assertEqual(self.scan()["errors"], 1)
        self.assertEqual(reviewed_faces(self.db), [])
        self.assertEqual(self.scan()["indexed"], 1)
        decisions = [(r["id"], r["status"]) for r in reviewed_faces(self.db)]
        self.assertEqual(decisions, [(c["id"], "rejected"), (b["id"], "confirmed")])
        self.assertEqual(len(unreviewed_faces(self.db)), 1)

    def test_replacements_discard_old_vectors_and_reject_stale_decisions(self):
        photo = self.archive / "one.jpg"
        photo.write_bytes(b"one")
        self.scan()
        old = unreviewed_faces(self.db)[0]["id"]
        review_face(self.db, old, self.first)
        photo.write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "изменилась"):
            review_face(self.db, old, self.second)
        with self.assertRaisesRegex(ValueError, "изменилась"):
            return_to_review(self.db, old)
        self.scan()
        for size in range(1, 5):
            photo.write_bytes(b"x" * size)
            self.scan()
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0], 1)
        self.assertGreater(unreviewed_faces(self.db)[0]["id"], old)
        with self.assertRaises(ValueError):
            review_face(self.db, old, None)

    def test_missing_files_hidden_only_after_completed_scan_of_their_folder(self):
        photo = self.archive / "one.jpg"
        photo.write_bytes(b"one")
        self.scan()
        face = unreviewed_faces(self.db)[0]["id"]
        review_face(self.db, face, self.first)
        other = self.root / "архив-2"
        other.mkdir()
        moved = photo.rename(other / photo.name)
        with self.assertRaisesRegex(ValueError, "недоступно"):
            review_face(self.db, face, None)
        scan_archive(self.db, self.engine, other)
        self.scan(cancelled=lambda: True)
        self.assertEqual(len(search_faces(self.db, self.first)), 1)
        self.scan()
        self.assertEqual(search_faces(self.db, self.first), [])
        self.assertEqual(reviewed_faces(self.db), [])
        self.assertEqual(len(unreviewed_faces(self.db)), 1)
        moved.rename(photo)
        self.scan()
        self.assertEqual(search_faces(self.db, self.first)[0]["id"], face)

    def test_oversize_file_rejected_before_decode(self):
        with patch("face_app.core.MAX_IMAGE_BYTES", 3), patch("face_app.core.cv2.imdecode") as decode:
            with self.assertRaisesRegex(ValueError, "лимит"):
                read_image(self.ref)
            decode.assert_not_called()

    def test_change_during_inference_never_commits_outdated_boxes(self):
        photo = self.archive / "one.jpg"
        photo.write_bytes(b"one")

        def replace(path):
            result = TestEngine().extract(path)
            path.write_bytes(b"replacement")
            return result

        with patch.object(self.engine, "extract", side_effect=replace):
            self.assertEqual(self.scan()["errors"], 1)
        self.assertEqual(unreviewed_faces(self.db), [])
        self.assertEqual(self.scan()["indexed"], 1)

    def test_duplicate_reference_and_removal(self):
        add_reference(self.db, self.engine, self.first, self.ref)
        copy = self.root / "copy.jpg"
        copy.write_bytes(self.ref.read_bytes())
        for employee, path in [(self.first, self.ref), (self.second, copy)]:
            with self.assertRaisesRegex(ValueError, "уже"):
                add_reference(self.db, self.engine, employee, path)
        for i in range(2):
            (self.archive / f"{i}.jpg").write_bytes(b"person")
        self.scan()
        matches = search_faces(self.db, self.first)
        self.assertEqual(len(matches), 2)
        review_face(self.db, matches[0]["id"], self.second)
        self.assertIsNone(search_faces(self.db, self.second)[0]["score"])
        ref_id = employee_references(self.db, self.first)[0]["id"]
        delete_reference(self.db, ref_id)
        self.assertEqual(search_faces(self.db, self.first), [])
        self.assertEqual(search_faces(self.db, self.second)[0]["status"], "confirmed")
        self.assertEqual(unreviewed_faces(self.db)[0]["status"], "unknown")
        self.assertEqual(self.ref.read_bytes(), b"reference")

    def test_reference_update_is_atomic(self):
        with patch("face_app.core._rematch", side_effect=ValueError("test")):
            with self.assertRaises(ValueError):
                add_reference(self.db, self.engine, self.first, self.ref)
        self.assertEqual(employee_references(self.db, self.first), [])

    def test_reference_change_while_scanning(self):
        for i in range(3):
            (self.archive / f"{i}.jpg").write_bytes(b"person")
        with closing(open_db(self.db_path)) as writer:

            def progress(n, total, path):
                if n == 1:
                    add_reference(writer, self.engine, self.first, self.ref)

            self.scan(progress=progress)
        self.assertEqual(len(search_faces(self.db, self.first)), 3)
        self.assertEqual(self.scan()["skipped"], 3)

    def test_filter_and_pagination_use_the_entire_queue(self):
        add_reference(self.db, self.engine, self.first, self.ref)
        for i in range(205):
            (self.archive / f"Лето_{i:03}.png").write_bytes(b"person")
        self.scan()
        first_page = unreviewed_faces(self.db)
        tail = unreviewed_faces(self.db, offset=200)
        self.assertEqual((len(first_page), len(tail)), (200, 5))
        self.assertFalse({r["id"] for r in tail} & {r["id"] for r in first_page})
        rows = unreviewed_faces(self.db, query="семен ЛЕТО_204")
        self.assertEqual([r["id"] for r in rows], [tail[-1]["id"]])
        for r in first_page + tail:
            review_face(self.db, r["id"], self.first)
        self.assertEqual(len(reviewed_faces(self.db, limit=200, offset=200)), 5)
        self.assertEqual(len(reviewed_faces(self.db, query="ЛЕТО_000")), 1)

    def test_cancel_and_resume(self):
        for i in range(3):
            (self.archive / f"{i}.jpg").write_bytes(b"person")
        seen = []
        stats = self.scan(progress=lambda n, *_: seen.append(n), cancelled=lambda: bool(seen))
        self.assertEqual((stats["indexed"], stats["total"]), (1, 3))
        self.assertEqual(self.scan()["indexed"], 2)


class ModelTests(unittest.TestCase):
    def test_bundled_models(self):
        models = Path(__file__).resolve().parents[1] / "models"
        for name, digest in (
            (DETECTOR_NAME, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
            (RECOGNIZER_NAME, "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
        ):
            self.assertEqual(hashlib.sha256((models / name).read_bytes()).hexdigest(), digest)
        engine = FaceEngine(models)
        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder) / "Без лиц.png"
            photo.write_bytes(cv2.imencode(".png", np.zeros((128, 128, 3), np.uint8))[1].tobytes())
            self.assertEqual(engine.extract(photo), [])
            self.assertEqual(engine.recognizer.feature(np.zeros((112, 112, 3), np.uint8)).size, 128)
            with self.assertRaisesRegex(FileNotFoundError, DETECTOR_NAME):
                FaceEngine(Path(folder))
