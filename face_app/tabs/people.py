from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..core import (
    add_employee,
    delete_employee,
    employee_references,
    employees,
)
from . import USER_ROLE, person_label


class PeopleTab:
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
