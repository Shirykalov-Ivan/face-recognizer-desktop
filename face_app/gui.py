from __future__ import annotations

import os
import sqlite3
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import cv2
from PySide6.QtCore import QLockFile, QStandardPaths, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QTabWidget,
)

from .core import (
    IMAGE_SUFFIXES,
    FaceEngine,
    add_reference,
    delete_reference,
    open_db,
    read_image,
    require_current_photo,
    scan_archive,
)
from .monitor import signature
from .storage import relocate_storage
from .tabs import USER_ROLE
from .tabs.indexing import IndexingTab
from .tabs.people import PeopleTab
from .tabs.review import ReviewTab
from .tabs.search import SearchTab

APP_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = APP_DIR / "models"

# The Linux opencv-python wheel points Qt at its own Qt 5 platform plugins.
# Preserve any paths set by the user or a system Qt installation.
if sys.platform.startswith("linux"):
    cv_qt = Path(cv2.__file__).parent / "qt"
    for key in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if key in os.environ and Path(os.environ[key]).parent == cv_qt:
            del os.environ[key]


def data_path() -> Path:
    base = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
    return base / "photo_index.sqlite3"


class IndexInUseError(Exception):
    """Another application window owns this index."""


class DatabaseWorker(QThread):
    """Keep model inference and bulk writes off the GUI thread."""

    def __init__(self, db_path, operation=None):
        super().__init__()
        self.db_path = db_path
        self.operation = operation
        self.result = None
        self.error = None

    def run(self):
        try:
            db = open_db(self.db_path)
            try:
                self.result = self.process(db)
            finally:
                db.close()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__

    def process(self, db):
        return self.operation(db)


class ScanWorker(DatabaseWorker):
    progress = Signal(int, int, str)

    def __init__(self, db_path, row, automatic):
        super().__init__(db_path)
        self.row = row
        self.automatic = automatic
        self.mark = None
        self.last_update = 0

    def report(self, number, total, path):
        now = monotonic()
        if number == total or now - self.last_update >= 0.1:
            self.progress.emit(number, total, path)
            self.last_update = now

    def process(self, db):
        def observed(snapshot):
            self.mark = signature(snapshot)

        return scan_archive(
            db,
            FaceEngine(MODEL_DIR),
            Path(self.row["root"]),
            self.report,
            self.isInterruptionRequested,
            automatic=self.automatic,
            observed=observed,
            storage_id=self.row["id"],
        )


class MainWindow(QMainWindow, PeopleTab, IndexingTab, SearchTab, ReviewTab):
    def __init__(self, db_path: Path | None = None):
        super().__init__()
        self.setWindowTitle("Поиск сотрудников на фото")
        self.resize(1100, 700)
        self.setStyleSheet((Path(__file__).with_name("style.qss")).read_text(encoding="utf-8"))
        self.db_path = (db_path or data_path()).resolve()
        self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._lock = QLockFile(f"{self.db_path}.lock")
        self._lock.setStaleLockTime(0)
        if not self._lock.tryLock(0):
            if self._lock.error() == QLockFile.LockError.LockFailedError:
                raise IndexInUseError("Эта база уже открыта. Перейдите в запущенное окно приложения.")
            raise OSError("Не удалось заблокировать базу. Проверьте права на папку данных.")
        with ExitStack() as cleanup:
            cleanup.callback(self._lock.unlock)
            self.db = open_db(self.db_path)
            cleanup.callback(self.db.close)
            self._setup_tabs()
            self._resources = cleanup.pop_all()

    def _setup_tabs(self):
        self.thread = None
        self.search_rows = []
        self.review_rows = []
        self.review_offset = 0

        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(self.make_people_tab(), "Сотрудники")
        tabs.addTab(self.make_index_tab(), "Хранилища")
        tabs.addTab(self.make_search_tab(), "Поиск")
        self.review_tab = self.make_review_tab()
        tabs.addTab(self.review_tab, "Проверка")
        self.setCentralWidget(tabs)
        self.statusBar().showMessage(f"База: {self.db_path}")
        self.reload_storages()
        self.refresh_people()
        self.refresh_review()

    def error(self, exc):
        QMessageBox.warning(self, "Ошибка", str(exc))

    def update_controls(self):
        idle = self.thread is None
        selected = self.people_list.currentItem() is not None
        self.add_button.setEnabled(idle)
        self.name_input.setEnabled(idle)
        self.ref_button.setEnabled(idle and selected)
        self.remove_ref_button.setEnabled(idle and self.reference_list.currentItem() is not None)
        self.delete_button.setEnabled(idle and selected)
        self.update_storage_controls(idle)
        self.stop_button.setEnabled(isinstance(self.thread, ScanWorker) or bool(self.moving))
        self.review_tab.setEnabled(idle)

    def create_reference(self):
        selected = self.people_list.currentItem()
        if not selected or self.thread:
            return
        employee_id = selected.data(USER_ROLE)
        patterns = " ".join(f"*{s} *{s.upper()}" for s in sorted(IMAGE_SUFFIXES))
        path, _ = QFileDialog.getOpenFileName(self, "Эталонное фото", "", f"Изображения ({patterns})")
        if path:

            def add(db):
                add_reference(db, FaceEngine(MODEL_DIR), employee_id, Path(path))

            self.start_worker(DatabaseWorker(self.db_path, add))

    def remove_reference(self):
        item = self.reference_list.currentItem()
        if not item or self.thread:
            return
        ref_id = item.data(USER_ROLE)
        answer = QMessageBox.question(
            self,
            "Удалить эталон?",
            f"Удалить эталон «{item.text()}» из базы?\nФайл останется на диске.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.start_worker(DatabaseWorker(self.db_path, lambda db: delete_reference(db, ref_id)))

    def launch_move(self, key, folder):
        def move(db):
            relocate_storage(db, key, folder, QThread.currentThread().isInterruptionRequested)

        self.start_worker(DatabaseWorker(self.db_path, move))

    def launch_scan(self, row, automatic):
        self.progress.setRange(0, 0)
        self.scan_status.setText(f"Поиск фотографий в {row['root']}…")
        worker = ScanWorker(self.db_path, row, automatic)
        worker.progress.connect(self.update_progress)
        self.start_worker(worker)

    def start_worker(self, worker):
        if self.thread is not None:
            return
        self.thread = worker
        self.thread.finished.connect(self.worker_finished)
        self.update_controls()
        if self.moving:
            self.statusBar().showMessage("Проверка содержимого нового хранилища…")
        elif not isinstance(worker, ScanWorker):
            self.statusBar().showMessage("Обновление эталонов и совпадений…")
        self.thread.start()

    def stop_scan(self):
        self.schedule.pending.clear()
        if isinstance(self.thread, ScanWorker) or self.moving:
            self.thread.requestInterruption()
            self.stop_button.setEnabled(False)
            self.scan_status.setText("Останавливаю индексацию…")

    def worker_finished(self):
        worker = self.thread
        self.thread = None
        worker.deleteLater()
        self.update_controls()
        self.statusBar().showMessage(f"База: {self.db_path}")
        if isinstance(worker, ScanWorker):
            key = worker.row["id"]
            if worker.mark is not None or not worker.automatic:
                self.schedule.record(worker.row, worker.mark)
            if worker.mark is not None:
                self.schedule.online[key] = True
            if worker.error:
                self.progress.setRange(0, 1)
                self.progress.reset()
                self.scan_status.setText(f"{worker.row['root']} — {worker.error}")
                if not worker.automatic:
                    self.error(worker.error)
            else:
                self.scan_done(worker.result, worker.row["root"])
            self.reload_storages()
        elif self.moving:
            key = self.moving
            self.moving = None
            if not worker.error:
                self.schedule.reset(key)
                self.reload_storages(key)
                self.scan_status.setText("Путь изменён. Разметка сохранена.")
            else:
                self.error(worker.error)
        else:
            self.refresh_people()
            if worker.error:
                self.error(worker.error)
        self.update_controls()
        self.refresh_review()
        self.show_search_results()
        self.run_pending()

    def open_result(self):
        index = self.results_list.currentRow()
        if 0 <= index < len(self.search_rows):
            try:
                path = require_current_photo(self.search_rows[index])
            except ValueError as exc:
                self.error(str(exc))
                return
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                self.error(f"Не удалось открыть фото во внешней программе:\n{path}")

    @staticmethod
    def draw_preview(label: QLabel, row):
        # Use the same decoder and EXIF orientation as the detector.
        try:
            path = require_current_photo(row)
        except ValueError as exc:
            label.setText(str(exc).splitlines()[0])
            return
        try:
            data = read_image(path)
        except (OSError, ValueError, cv2.error):
            label.setText("Исходное фото недоступно")
            return
        height, width = data.shape[:2]
        image = QImage(data.data, width, height, data.strides[0], QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(image)
        painter = QPainter(pixmap)
        painter.setPen(QPen(QColor("#ff4d35"), max(3, width // 300)))
        painter.drawRect(row["x"], row["y"], row["w"], row["h"])
        painter.end()
        label.setPixmap(
            pixmap.scaled(
                label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        )

    def closeEvent(self, event):
        if self.thread is not None:
            self.stop_scan()
            self.statusBar().showMessage("Дождитесь завершения операции и закройте окно ещё раз.")
            event.ignore()
            return
        self.monitor_timer.stop()
        self.initial_probe.stop()
        self.closed = True
        if self.probe and self.probe.isRunning():
            self.probe.requestInterruption()
            self.setEnabled(False)
            self.statusBar().showMessage("Завершаю проверку доступности хранилищ…")
            event.ignore()
            return
        self._resources.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("EmployeePhotoSearch")
    try:
        window = MainWindow()
    except IndexInUseError as exc:
        QMessageBox.information(None, "Приложение уже запущено", str(exc))
        return 0
    except (OSError, sqlite3.Error, ValueError) as exc:
        QMessageBox.critical(None, "Не удалось открыть базу", str(exc))
        return 1
    window.show()
    return app.exec()
