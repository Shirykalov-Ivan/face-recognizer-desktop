from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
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
    employees,
    search_faces,
)
from . import person_label, score_label


class SearchTab:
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
        layout.addWidget(splitter, 1)
        self.search_info = QLabel("Предполагаемые совпадения требуют проверки оператором.")
        layout.addWidget(self.search_info)
        return page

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
