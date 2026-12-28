import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from face_app import gui
from face_app.core import add_employee, feature_bytes, open_db, review_face


class MissingPhotoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setApplicationName("EmployeePhotoSearchTest")

    def test_missing_search_result_shows_error_without_opening(self):
        with tempfile.TemporaryDirectory() as folder:
            db_path = Path(folder) / "index.sqlite3"
            missing = Path(folder) / "missing.pgm"
            with patch.object(gui, "data_path", return_value=db_path):
                window = gui.MainWindow()
            try:
                window.search_rows = [{"path": str(missing), "x": 1, "y": 1, "w": 30, "h": 30}]
                window.results_list.addItem("missing.pgm")
                window.results_list.setCurrentRow(0)
                self.assertIn("недоступно", window.preview.text())
                messages = []
                window.error = messages.append
                with patch.object(gui, "QDesktopServices") as desktop:
                    window.open_result()
                desktop.openUrl.assert_not_called()
                self.assertEqual(len(messages), 1)
                self.assertIn(str(missing), messages[0])
            finally:
                window.close()

    def test_reviewed_list_can_restore_a_rejected_face(self):
        with tempfile.TemporaryDirectory() as folder:
            db_path = Path(folder) / "index.sqlite3"
            db = open_db(db_path)
            employee_id = add_employee(db, "Иванов Иван")
            other_id = add_employee(db, "Петров Пётр")
            photo = Path(folder) / "group.jpg"
            photo.write_bytes(b"photo")
            photo_id = db.execute(
                "INSERT INTO photos(path,size,mtime_ns) VALUES (?,?,?)",
                (str(photo), photo.stat().st_size, photo.stat().st_mtime_ns),
            ).lastrowid
            face_id = db.execute(
                """INSERT INTO faces(photo_id,x,y,w,h,embedding)
                                VALUES (?,?,?,?,?,?)""",
                (photo_id, 1, 1, 30, 30, feature_bytes(np.array([1.0, 0.0]))),
            ).lastrowid
            db.commit()
            review_face(db, face_id, None)
            db.close()
            with patch.object(gui, "data_path", return_value=db_path):
                window = gui.MainWindow()
            try:
                window.review_mode.setCurrentIndex(1)
                self.assertEqual(window.review_list.count(), 1)
                window.review_filter.setText("group.jpg")
                window.review_list.setCurrentRow(0)
                window.undo_review()
                self.assertEqual(window.review_mode.currentData(), "pending")
                self.assertEqual(window.review_list.count(), 1)
                self.assertEqual(window.review_rows[window.review_list.currentRow()]["id"], face_id)
                self.assertIsNone(window.review_employee.currentData())
                window.review_employee.setCurrentIndex(window.review_employee.findData(employee_id))
                window.confirm_review()
                window.review_mode.setCurrentIndex(1)
                self.assertEqual(window.review_list.count(), 1)
                window.review_list.setCurrentRow(0)
                window.review_employee.setCurrentIndex(window.review_employee.findData(other_id))
                window.confirm_review()
                changed = window.db.execute(
                    "SELECT employee_id, status FROM faces WHERE id=?", (face_id,)
                ).fetchone()
                self.assertEqual((changed["employee_id"], changed["status"]), (other_id, "confirmed"))
                window.review_list.setCurrentRow(0)
                window.undo_review()
                restored = window.db.execute(
                    "SELECT employee_id, status FROM faces WHERE id=?", (face_id,)
                ).fetchone()
                self.assertEqual((restored["employee_id"], restored["status"]), (None, "unknown"))
            finally:
                window.close()


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.window = gui.MainWindow(self.root / "index.sqlite3")
        self.addCleanup(self.window.close)
        self.messages = []
        self.window.error = self.messages.append
        self.db = self.window.db
        self.person = add_employee(self.db, "Петров Пётр")
        self.window.refresh_people()

    def wait_worker(self):
        worker = self.window.thread
        self.assertIsNotNone(worker)
        self.assertTrue(worker.wait(10000))
        self.app.processEvents()
        self.assertIsNone(self.window.thread)

    def test_blank_path_does_not_scan_working_directory(self):
        self.window.folder_input.setText("   ")
        with patch.object(gui, "ScanWorker") as worker:
            self.window.start_scan()
            worker.assert_not_called()
        self.assertEqual(len(self.messages), 1)

    def test_window_lock_is_per_database_and_released_on_close(self):
        path = self.window.db_path
        with self.assertRaises(gui.IndexInUseError):
            gui.MainWindow(path)
        independent = gui.MainWindow(self.root / "other.sqlite3")
        independent.close()
        self.window.close()
        reopened = gui.MainWindow(path)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.people_list.count(), 1)

    def test_startup_error_releases_lock(self):
        path = self.root / "other.sqlite3"
        with patch.object(gui, "open_db", side_effect=OSError("unavailable")):
            with self.assertRaises(OSError):
                gui.MainWindow(path)
        reopened = gui.MainWindow(path)
        reopened.close()

    def test_changed_file_is_not_previewed_or_opened(self):
        photo = self.root / "file.png"
        photo.write_bytes(b"original")
        self.window.search_rows = [
            {"path": str(photo), "size": photo.stat().st_size, "mtime_ns": photo.stat().st_mtime_ns}
        ]
        photo.write_bytes(b"changed content")
        self.window.results_list.addItem(photo.name)
        with patch.object(gui, "QDesktopServices") as desktop, patch.object(gui, "read_image") as read:
            self.window.results_list.setCurrentRow(0)
            self.window.open_result()
            read.assert_not_called()
            desktop.openUrl.assert_not_called()
        self.assertIn("изменилась", self.window.preview.text())
        self.assertIn("изменилась", self.messages[0])

    def test_namesakes_selected_by_id(self):
        other = add_employee(self.db, "Петров Пётр")
        self.window.refresh_people()
        path = self.root / "test.jpg"
        path.write_bytes(b"photo")
        with self.db:
            photo = self.db.execute(
                "INSERT INTO photos(path,size,mtime_ns) VALUES (?,?,?)",
                (str(path), path.stat().st_size, path.stat().st_mtime_ns),
            ).lastrowid
            self.db.execute(
                """INSERT INTO faces(photo_id,x,y,w,h,embedding,employee_id,status)
                               VALUES (?,0,0,20,20,?,?,'suggested')""",
                (photo, b"", other),
            )
        self.window.search_input.setText("петр")
        self.window.run_search()
        combo = self.window.person_combo
        self.assertNotEqual(combo.itemText(0), combo.itemText(1))
        self.window.refresh_review()
        self.window.review_list.setCurrentRow(0)
        self.assertEqual(self.window.review_employee.currentData(), other)
        self.window.confirm_review()
        self.assertEqual(self.db.execute("SELECT employee_id FROM faces").fetchone()[0], other)

    def test_scan_and_reference_workers_refresh_search(self):
        window = self.window
        folder = self.root / "снимки"
        folder.mkdir()
        (folder / "test.jpg").write_bytes(b"photo")
        ref = self.root / "ref.jpg"
        ref.write_bytes(b"reference")
        window.folder_input.setText(str(folder))
        window.search_input.setText("петр")
        window.run_search()
        with patch.object(gui, "FaceEngine") as engine:
            engine.return_value.extract.return_value = [((0, 0, 20, 20), np.array([1.0, 0.0]))]
            with patch.object(gui.QFileDialog, "getOpenFileName", return_value=(str(ref), "")):
                window.create_reference()
                self.assertFalse(window.scan_button.isEnabled())
                self.wait_worker()
            self.assertEqual(window.reference_list.count(), 1)
            window.start_scan()
            self.assertFalse(window.ref_button.isEnabled())
            self.assertFalse(window.remove_ref_button.isEnabled())
            self.wait_worker()
            self.assertEqual(window.results_list.count(), 1)
            self.assertTrue(window.ref_button.isEnabled())
            window.reference_list.setCurrentRow(0)
            with patch.object(gui.QMessageBox, "question", return_value=gui.QMessageBox.StandardButton.Yes):
                window.remove_reference()
                self.wait_worker()
            self.assertEqual(window.reference_list.count(), 0)
            self.assertEqual(window.results_list.count(), 0)
            self.assertTrue(ref.exists())
        self.assertFalse(self.messages)

    def test_storages_queue_filters_and_reconnect(self):
        window = self.window
        window.initial_probe.stop()
        window.monitor_timer.stop()
        folders = [self.root / name for name in ("Архив", "Сотрудники")]
        with patch.object(gui, "FaceEngine") as engine, patch("face_app.core.time.sleep"):
            engine.return_value.extract.return_value = [((0, 0, 20, 20), np.array([1.0, 0.0]))]
            for folder in folders:
                folder.mkdir()
                with patch.object(gui.QFileDialog, "getExistingDirectory", return_value=str(folder)):
                    window.choose_button.click()
                self.assertIsNone(window.thread)
                window.scan_button.click()
                self.wait_worker()
                (folder / "test.jpg").write_bytes(b"photo")
            window.check_archives()
            self.assertTrue(window.probe.wait(5000))
            self.app.processEvents()
            self.assertEqual(len(window.schedule.pending), 1)
            first_worker = window.thread
            self.assertTrue(first_worker.wait(5000))
            self.app.processEvents()
            self.assertIsNot(window.thread, first_worker)
            self.wait_worker()
            self.assertEqual(engine.return_value.extract.call_count, 2)
            for row in window.review_rows:
                review_face(self.db, row["id"], self.person)
            window.search_input.setText("петров")
            window.run_search()
            self.assertEqual(window.results_list.count(), 2)
            actions = window.scope_menu.actions()
            actions[2].trigger()
            self.assertEqual(len(window.search_rows), 1)
            self.assertEqual(Path(window.search_rows[0]["path"]).parent, folders[0].resolve())
            actions[3].trigger()
            self.assertEqual(window.results_list.count(), 2)
            actions[0].trigger()
            self.assertFalse(window.scope_ids)
            window.storage_list.setCurrentItem(window.storage_list.topLevelItem(0))
            window.toggle_button.click()
            self.assertFalse(window.scan_button.isEnabled())
            self.assertEqual(window.results_list.count(), 2)
            window.toggle_button.click()
            self.assertTrue(window.scan_button.isEnabled())
            window.mode_combo.setCurrentIndex(window.mode_combo.findData("interval"))
            window.mode_combo.activated.emit(window.mode_combo.currentIndex())
            window.minutes.setValue(45)
            window.minutes.editingFinished.emit()
            self.assertEqual(window.current_archive()["minutes"], 45)
            moved = folders[0].rename(self.root / "Перенос")
            with patch.object(gui.QFileDialog, "getExistingDirectory", return_value=str(moved)):
                window.move_button.click()
                self.wait_worker()
            self.assertEqual(window.current_archive()["root"], str(moved.resolve()))
            self.assertEqual(len(window.search_rows), 2)
            with patch.object(gui.QMessageBox, "question", return_value=gui.QMessageBox.StandardButton.No):
                window.forget_button.click()
                self.assertEqual(len(window.archives), 2)
            with patch.object(gui.QMessageBox, "question", return_value=gui.QMessageBox.StandardButton.Yes):
                window.forget_button.click()
                self.assertEqual(len(window.archives), 1)
                self.assertEqual(len(window.search_rows), 1)
            self.assertTrue((moved / "test.jpg").exists())
            self.assertFalse(self.messages)

    def test_exif_rotation_matches_detector_coordinates(self):
        import cv2

        # EXIF orientation 6 rotates this landscape JPEG clockwise.
        photo = self.root / "rotated.jpg"
        raw = cv2.imencode(".jpg", np.zeros((60, 100, 3), dtype=np.uint8))[1].tobytes()
        exif = bytes.fromhex("ffe1002245786966000049492a0008000000010012010300010000000600000000000000")
        photo.write_bytes(raw[:2] + exif + raw[2:])
        label = self.window.preview
        label.resize(600, 600)
        self.window.draw_preview(
            label,
            {
                "path": str(photo),
                "x": 10,
                "y": 70,
                "w": 20,
                "h": 20,
                "size": photo.stat().st_size,
                "mtime_ns": photo.stat().st_mtime_ns,
            },
        )
        image = label.pixmap().toImage()
        self.assertEqual((image.width(), image.height()), (360, 600))
        self.assertGreater(image.pixelColor(60, 420).red(), 200)

    def test_worker_failure_recovers_controls(self):
        self.window.folder_input.setText(str(self.root))
        with patch.object(gui, "FaceEngine", side_effect=FileNotFoundError("missing.onnx")):
            self.window.start_scan()
            self.wait_worker()
        self.assertEqual(self.messages, ["missing.onnx"])
        self.assertTrue(self.window.scan_button.isEnabled())
        self.assertTrue(self.window.ref_button.isEnabled())
        self.assertFalse(self.window.stop_button.isEnabled())


if __name__ == "__main__":
    unittest.main()
