from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class IndexingTab:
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

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Архив фотографий")
        if folder:
            self.folder_input.setText(folder)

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
