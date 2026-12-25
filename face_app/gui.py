from __future__ import annotations

import os
import sys
from pathlib import Path
from time import monotonic

import cv2
from PySide6.QtCore import QStandardPaths, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .core import (
    IMAGE_SUFFIXES,
    FaceEngine,
    add_employee,
    add_reference,
    delete_employee,
    delete_reference,
    employee_references,
    employees,
    open_db,
    read_image,
    return_to_review,
    review_face,
    reviewed_faces,
    scan_archive,
    search_faces,
    unreviewed_faces,
)

APP_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = APP_DIR / "models"
PAGE_SIZE = 200
USER_ROLE = Qt.ItemDataRole.UserRole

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


def person_label(name, employee_id):
    return f"{name}  ·  №{employee_id}"


def score_label(row):
    return f" ({row['score']:.2f})" if row["score"] is not None else ""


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

    def __init__(self, db_path: Path, folder: Path):
        super().__init__(db_path)
        self.folder = folder
        self.last_update = 0

    def report(self, number, total, path):
        now = monotonic()
        if number == total or now - self.last_update >= 0.1:
            self.progress.emit(number, total, path)
            self.last_update = now

    def process(self, db):
        return scan_archive(db, FaceEngine(MODEL_DIR), self.folder, self.report, self.isInterruptionRequested)


class MainWindow(QMainWindow):
    def __init__(self, db_path: Path | None = None):
        super().__init__()
        self.setWindowTitle("Поиск сотрудников на фото")
        self.resize(1100, 700)
        self.setStyleSheet((Path(__file__).with_name("style.qss")).read_text(encoding="utf-8"))
        self.db_path = db_path or data_path()
        self.db = open_db(self.db_path)
        self.thread = None
        self.search_rows = []
        self.review_rows = []
        self.review_offset = 0

        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(self.make_people_tab(), "Сотрудники")
        tabs.addTab(self.make_index_tab(), "Индексация")
        tabs.addTab(self.make_search_tab(), "Поиск")
        self.review_tab = self.make_review_tab()
        tabs.addTab(self.review_tab, "Проверка")
        self.setCentralWidget(tabs)
        self.statusBar().showMessage(f"База: {self.db_path}")
        self.refresh_people()
        self.refresh_review()

    def make_people_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QHBoxLayout()
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Фамилия Имя Отчество")
        self.name_input.returnPressed.connect(self.create_employee)
        self.add_button = QPushButton("Добавить сотрудника")
        self.add_button.clicked.connect(self.create_employee)
        form.addWidget(self.name_input)
        form.addWidget(self.add_button)
        layout.addLayout(form)

        splitter = QSplitter()
        people = QWidget()
        left = QVBoxLayout(people)
        left.setContentsMargins(0, 8, 4, 0)
        self.people_title = QLabel("Сотрудники")
        self.people_title.setObjectName("section")
        left.addWidget(self.people_title)
        self.people_list = QListWidget()
        self.people_list.currentItemChanged.connect(self.refresh_references)
        left.addWidget(self.people_list)
        self.delete_button = QPushButton("Удалить сотрудника")
        self.delete_button.clicked.connect(self.remove_employee)
        left.addWidget(self.delete_button)
        splitter.addWidget(people)

        refs = QWidget()
        right = QVBoxLayout(refs)
        right.setContentsMargins(4, 8, 0, 0)
        self.reference_title = QLabel("Эталонные фото")
        self.reference_title.setObjectName("section")
        right.addWidget(self.reference_title)
        self.reference_list = QListWidget()
        self.reference_list.currentItemChanged.connect(self.update_controls)
        right.addWidget(self.reference_list)
        buttons = QHBoxLayout()
        self.ref_button = QPushButton("Добавить эталон")
        self.ref_button.clicked.connect(self.create_reference)
        self.remove_ref_button = QPushButton("Удалить эталон")
        self.remove_ref_button.clicked.connect(self.remove_reference)
        buttons.addWidget(self.ref_button)
        buttons.addWidget(self.remove_ref_button)
        right.addLayout(buttons)
        splitter.addWidget(refs)
        splitter.setSizes([500, 500])
        layout.addWidget(splitter, 1)
        layout.addWidget(QLabel("Выберите 2–5 разных снимков сотрудника. На каждом должно быть одно лицо."))
        return page

    def make_index_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        self.folder_input = QLineEdit()
        self.folder_input.setPlaceholderText("Папка с фотографиями")
        self.choose_button = QPushButton("Выбрать папку")
        self.choose_button.clicked.connect(self.choose_folder)
        row.addWidget(self.folder_input)
        row.addWidget(self.choose_button)
        layout.addLayout(row)
        controls = QHBoxLayout()
        self.scan_button = QPushButton("Индексировать новые и изменённые фото")
        self.scan_button.clicked.connect(self.start_scan)
        self.stop_button = QPushButton("Остановить после текущего фото")
        self.stop_button.clicked.connect(self.stop_scan)
        controls.addWidget(self.scan_button)
        controls.addWidget(self.stop_button)
        layout.addLayout(controls)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        self.scan_status = QLabel("Поиск включает все вложенные папки.")
        self.scan_status.setWordWrap(True)
        self.scan_status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.scan_status)
        layout.addStretch()
        return page

    def make_search_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Фамилия, имя или ФИО")
        self.search_input.returnPressed.connect(self.run_search)
        button = QPushButton("Найти")
        button.clicked.connect(self.run_search)
        row.addWidget(self.search_input)
        row.addWidget(button)
        layout.addLayout(row)
        self.person_combo = QComboBox()
        self.person_combo.currentIndexChanged.connect(self.show_search_results)
        layout.addWidget(self.person_combo)
        splitter = QSplitter()
        self.results_list = QListWidget()
        self.results_list.currentRowChanged.connect(self.preview_search)
        self.results_list.itemDoubleClicked.connect(self.open_result)
        self.preview = QLabel("Выберите результат")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(350, 260)
        splitter.addWidget(self.results_list)
        splitter.addWidget(self.preview)
        splitter.setSizes([450, 700])
        layout.addWidget(splitter)
        self.search_info = QLabel("Предполагаемые совпадения требуют проверки оператором.")
        layout.addWidget(self.search_info)
        return page

    def make_review_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        filters = QHBoxLayout()
        self.review_mode = QComboBox()
        self.review_mode.addItem("Ожидают проверки", "pending")
        self.review_mode.addItem("Обработанные лица", "reviewed")
        self.review_mode.currentIndexChanged.connect(self.reset_review)
        self.review_filter = QLineEdit()
        self.review_filter.setPlaceholderText("Поиск по имени сотрудника или пути к фото")
        self.review_filter.setClearButtonEnabled(True)
        self.filter_timer = QTimer(self)
        self.filter_timer.setSingleShot(True)
        self.filter_timer.setInterval(180)
        self.filter_timer.timeout.connect(self.reset_review)
        self.review_filter.textChanged.connect(self.schedule_filter)
        refresh = QPushButton("Обновить список")
        refresh.clicked.connect(self.refresh_review)
        filters.addWidget(self.review_mode)
        filters.addWidget(self.review_filter)
        filters.addWidget(refresh)
        layout.addLayout(filters)
        splitter = QSplitter()
        self.review_list = QListWidget()
        self.review_list.currentRowChanged.connect(self.preview_review)
        self.review_preview = QLabel("Выберите лицо")
        self.review_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.review_preview.setMinimumSize(350, 260)
        splitter.addWidget(self.review_list)
        splitter.addWidget(self.review_preview)
        splitter.setSizes([450, 700])
        layout.addWidget(splitter)
        pages = QHBoxLayout()
        self.previous_button = QPushButton("Назад")
        self.previous_button.clicked.connect(self.previous_page)
        self.next_button = QPushButton("Далее")
        self.next_button.clicked.connect(self.next_page)
        self.page_label = QLabel()
        pages.addWidget(self.previous_button)
        pages.addWidget(self.page_label)
        pages.addWidget(self.next_button)
        pages.addStretch()
        layout.addLayout(pages)
        form = QFormLayout()
        self.review_employee = QComboBox()
        form.addRow("Это сотрудник:", self.review_employee)
        layout.addLayout(form)
        row = QHBoxLayout()
        confirm = QPushButton("Подтвердить выбранного")
        confirm.clicked.connect(self.confirm_review)
        reject = QPushButton("Не связывать с сотрудником")
        reject.clicked.connect(self.reject_review)
        self.return_button = QPushButton("Вернуть на проверку")
        self.return_button.clicked.connect(self.undo_review)
        self.return_button.setEnabled(False)
        row.addWidget(confirm)
        row.addWidget(reject)
        row.addWidget(self.return_button)
        layout.addLayout(row)
        return page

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
        self.scan_button.setEnabled(idle)
        self.folder_input.setEnabled(idle)
        self.choose_button.setEnabled(idle)
        self.stop_button.setEnabled(isinstance(self.thread, ScanWorker))
        self.review_tab.setEnabled(idle)

    def refresh_people(self, selected_id=None):
        current = self.people_list.currentItem()
        if selected_id is None and current:
            selected_id = current.data(USER_ROLE)
        self.people_list.clear()
        self.review_employee.clear()
        for person in employees(self.db):
            label = person_label(person["full_name"], person["id"])
            item = QListWidgetItem(f"{label}  ·  эталонов: {person['ref_count']}")
            item.setData(USER_ROLE, person["id"])
            self.people_list.addItem(item)
            if selected_id == person["id"]:
                self.people_list.setCurrentItem(item)
            self.review_employee.addItem(label, person["id"])
        self.review_employee.setCurrentIndex(-1)
        self.people_title.setText(f"Сотрудники ({self.people_list.count()})")
        if not self.people_list.currentItem() and self.people_list.count():
            self.people_list.setCurrentRow(0)
        self.update_controls()

    def refresh_references(self):
        self.reference_list.clear()
        selected = self.people_list.currentItem()
        self.reference_title.setText("Эталонные фото")
        if selected:
            employee_id = selected.data(USER_ROLE)
            self.reference_title.setText(f"Эталонные фото сотрудника №{employee_id}")
            for ref in employee_references(self.db, employee_id):
                item = QListWidgetItem(Path(ref["path"]).name)
                item.setToolTip(ref["path"])
                item.setData(USER_ROLE, ref["id"])
                self.reference_list.addItem(item)
        self.update_controls()

    def create_employee(self):
        if self.thread:
            return
        try:
            employee_id = add_employee(self.db, self.name_input.text())
            self.name_input.clear()
            self.refresh_people(employee_id)
            self.run_search()
        except Exception as exc:
            self.error(exc)

    def remove_employee(self):
        selected = self.people_list.currentItem()
        if not selected or self.thread:
            return
        employee_id = selected.data(USER_ROLE)
        answer = QMessageBox.question(
            self,
            "Удалить сотрудника?",
            f"Удалить карточку №{employee_id}, её эталоны и связанные записи лиц?\n"
            "Фотографии останутся на диске.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            try:
                delete_employee(self.db, employee_id)
                self.refresh_people()
                self.refresh_review()
                self.run_search()
            except Exception as exc:
                self.error(exc)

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

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Архив фотографий")
        if folder:
            self.folder_input.setText(folder)

    def start_scan(self):
        if self.thread:
            return
        raw = self.folder_input.text().strip()
        if not raw or not Path(raw).is_dir():
            self.error("Укажите существующую папку с фотографиями.")
            return
        self.progress.setRange(0, 0)
        self.scan_status.setText("Поиск фотографий…")
        worker = ScanWorker(self.db_path, Path(raw))
        worker.progress.connect(self.update_progress)
        self.start_worker(worker)

    def start_worker(self, worker):
        self.thread = worker
        self.thread.finished.connect(self.worker_finished)
        self.update_controls()
        if not isinstance(worker, ScanWorker):
            self.statusBar().showMessage("Обновление эталонов и совпадений…")
        self.thread.start()

    def stop_scan(self):
        if isinstance(self.thread, ScanWorker):
            self.thread.requestInterruption()
            self.stop_button.setEnabled(False)
            self.scan_status.setText("Останавливаю индексацию…")

    def update_progress(self, number, total, path):
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(number)
        self.scan_status.setText(f"{number} / {total}: {path}")

    def scan_done(self, stats):
        done = stats["indexed"] + stats["skipped"] + stats["errors"]
        state = "Остановлено" if done < stats["total"] else "Готово"
        self.progress.setRange(0, max(1, stats["total"]))
        self.progress.setValue(done)
        self.scan_status.setText(
            f"{state}. Обработано {done} из {stats['total']}. "
            f"Проиндексировано {stats['indexed']}, пропущено {stats['skipped']}, "
            f"ошибок {stats['errors']}. Найдено лиц в обработанных файлах — {stats['faces']}."
        )
        self.refresh_review()
        self.show_search_results()

    def worker_finished(self):
        worker = self.thread
        self.thread = None
        worker.deleteLater()
        self.update_controls()
        self.statusBar().showMessage(f"База: {self.db_path}")
        if isinstance(worker, ScanWorker) and not worker.error:
            self.scan_done(worker.result)
            return
        if isinstance(worker, ScanWorker):
            self.progress.setRange(0, 1)
            self.progress.reset()
            self.scan_status.setText("Индексация остановлена из-за ошибки.")
        else:
            self.refresh_people()
        self.refresh_review()
        self.show_search_results()
        if worker.error:
            self.error(worker.error)

    def run_search(self):
        selected = self.person_combo.currentData()
        self.person_combo.blockSignals(True)
        self.person_combo.clear()
        query = self.search_input.text().strip()
        if query:
            for person in employees(self.db, query):
                self.person_combo.addItem(person_label(person["full_name"], person["id"]), person["id"])
            index = self.person_combo.findData(selected)
            if index >= 0:
                self.person_combo.setCurrentIndex(index)
        self.person_combo.blockSignals(False)
        self.show_search_results()

    def show_search_results(self):
        self.results_list.clear()
        self.preview.clear()
        employee_id = self.person_combo.currentData()
        self.search_rows = search_faces(self.db, employee_id) if employee_id else []
        for row in self.search_rows:
            status = "подтверждено" if row["status"] == "confirmed" else "предположение"
            item = QListWidgetItem(f"{Path(row['path']).name} — {status}{score_label(row)}")
            item.setToolTip(row["path"])
            self.results_list.addItem(item)
        self.search_info.setText(
            f"Найдено лиц: {len(self.search_rows)}. Двойной щелчок открывает исходное фото."
        )

    def preview_search(self, index):
        if 0 <= index < len(self.search_rows):
            self.draw_preview(self.preview, self.search_rows[index])

    def open_result(self):
        index = self.results_list.currentRow()
        if 0 <= index < len(self.search_rows):
            path = Path(self.search_rows[index]["path"])
            if not path.is_file():
                self.error(
                    f"Исходное фото не найдено или недоступно:\n{path}\n\n"
                    "Возможно, файл удалён, перемещён или отключено хранилище."
                )
                return
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                self.error(f"Не удалось открыть фото во внешней программе:\n{path}")

    def schedule_filter(self):
        self.review_list.setCurrentRow(-1)
        self.review_offset = 0
        self.filter_timer.start()

    def reset_review(self):
        self.review_offset = 0
        self.refresh_review()

    def previous_page(self):
        self.change_page(-1)

    def next_page(self):
        self.change_page(1)

    def change_page(self, delta):
        self.review_offset = max(0, self.review_offset + delta * PAGE_SIZE)
        self.refresh_review()

    def refresh_review(self):
        self.filter_timer.stop()
        self.review_list.clear()
        self.review_preview.setText("Выберите лицо")
        self.review_employee.setCurrentIndex(-1)
        processed = self.review_mode.currentData() == "reviewed"
        self.return_button.setEnabled(processed)
        fetch = reviewed_faces if processed else unreviewed_faces
        query = self.review_filter.text()
        rows = fetch(self.db, PAGE_SIZE + 1, query=query, offset=self.review_offset)
        if not rows and self.review_offset:
            self.review_offset = 0
            rows = fetch(self.db, PAGE_SIZE + 1, query=query)
        self.previous_button.setEnabled(self.review_offset > 0)
        self.next_button.setEnabled(len(rows) > PAGE_SIZE)
        self.review_rows = rows[:PAGE_SIZE]
        first = self.review_offset + 1
        last = self.review_offset + len(self.review_rows)
        self.page_label.setText(f"{first}–{last}" if rows else "Нет результатов")
        for row in self.review_rows:
            name = (
                person_label(row["full_name"], row["employee_id"]) if row["full_name"] else "без сотрудника"
            )
            status = {
                "suggested": "предположение",
                "unknown": "неизвестно",
                "confirmed": "подтверждено",
                "rejected": "не учитывать",
            }[row["status"]]
            item = QListWidgetItem(f"{Path(row['path']).name} — {status}: {name}{score_label(row)}")
            item.setToolTip(row["path"])
            self.review_list.addItem(item)

    def preview_review(self, index):
        if 0 <= index < len(self.review_rows):
            row = self.review_rows[index]
            self.draw_preview(self.review_preview, row)
            self.review_employee.setCurrentIndex(self.review_employee.findData(row["employee_id"]))

    def confirm_review(self):
        employee_id = self.review_employee.currentData()
        if employee_id is None:
            self.error("Выберите сотрудника.")
            return
        self.save_review(employee_id)

    def reject_review(self):
        self.save_review(None)

    def save_review(self, employee_id):
        index = self.review_list.currentRow()
        if index < 0:
            self.error("Выберите лицо.")
            return
        try:
            review_face(self.db, self.review_rows[index]["id"], employee_id)
        except Exception as exc:
            self.error(exc)
        self.refresh_review()
        self.show_search_results()

    def undo_review(self):
        index = self.review_list.currentRow()
        if index < 0 or self.review_mode.currentData() != "reviewed":
            self.error("Выберите обработанное лицо.")
            return
        try:
            face = self.review_rows[index]
            return_to_review(self.db, face["id"])
            self.review_filter.setText(face["path"])
            self.review_mode.setCurrentIndex(0)
            for row_number, row in enumerate(self.review_rows):
                if row["id"] == face["id"]:
                    self.review_list.setCurrentRow(row_number)
                    break
            self.show_search_results()
        except Exception as exc:
            self.error(exc)

    @staticmethod
    def draw_preview(label: QLabel, row):
        # Use the same decoder and EXIF orientation as the detector.
        try:
            data = read_image(Path(row["path"]))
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
        self.db.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("EmployeePhotoSearch")
    window = MainWindow()
    window.show()
    return app.exec()
