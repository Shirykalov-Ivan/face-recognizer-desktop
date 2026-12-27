from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..core import (
    return_to_review,
    review_face,
    reviewed_faces,
    unreviewed_faces,
)
from . import person_label, score_label

PAGE_SIZE = 200


class ReviewTab:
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
