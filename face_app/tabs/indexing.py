from __future__ import annotations

import sqlite3
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..monitor import ArchiveProbe, Schedule
from ..storage import MODES, add_storage, configure_storage, remove_storage, storages
from . import USER_ROLE


class IndexingTab:
    def make_index_tab(self) -> QWidget:
        self.moving = self.probe = None
        self.closed = False
        self.schedule = Schedule()
        self.archives = {}
        page = QWidget()
        layout = QVBoxLayout(page)
        self.storage_list = QTreeWidget()
        self.storage_list.setObjectName("storages")
        self.storage_list.setRootIsDecorated(False)
        self.storage_list.setAlternatingRowColors(True)
        self.storage_list.setHeaderLabels(["Папка", "В индексе", "Состояние", "Обработка", "Последний обход"])
        header = self.storage_list.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.storage_list.currentItemChanged.connect(self.storage_selected)
        layout.addWidget(self.storage_list, 1)
        row = QHBoxLayout()
        self.folder_input = QLineEdit()
        self.folder_input.setReadOnly(True)
        self.folder_input.setPlaceholderText("Добавьте папку с фотографиями")
        row.addWidget(self.folder_input, 1)
        self.choose_button = QPushButton("Добавить папку")
        self.move_button = QPushButton("Изменить путь")
        self.toggle_button = QPushButton("Отключить")
        self.forget_button = QPushButton("Удалить из списка")
        for button, handler in (
            (self.choose_button, self.choose_folder),
            (self.move_button, self.move_folder),
            (self.toggle_button, self.toggle_storage),
            (self.forget_button, self.forget_storage),
        ):
            button.clicked.connect(handler)
            row.addWidget(button)
        layout.addLayout(row)
        options = QHBoxLayout()
        options.addWidget(QLabel("Режим обработки"))
        self.mode_combo = QComboBox()
        for code, label in MODES.items():
            self.mode_combo.addItem(label, code)
        self.mode_combo.activated.connect(self.save_mode)
        self.minutes = QSpinBox()
        self.minutes.setRange(1, 1440)
        self.minutes.setSuffix(" мин")
        self.minutes.setKeyboardTracking(False)
        self.minutes.valueChanged.connect(self.save_mode)
        options.addWidget(self.mode_combo)
        options.addWidget(self.minutes)
        options.addStretch()
        self.scan_button = QPushButton("Индексировать")
        self.scan_button.clicked.connect(self.start_scan)
        self.stop_button = QPushButton("Остановить очередь")
        self.stop_button.clicked.connect(self.stop_scan)
        options.addWidget(self.scan_button)
        options.addWidget(self.stop_button)
        layout.addLayout(options)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        self.scan_status = QLabel("Поиск включает все вложенные папки.")
        self.scan_status.setWordWrap(True)
        self.scan_status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.scan_status)
        self.monitor_timer = QTimer(self)
        self.monitor_timer.timeout.connect(self.check_archives)
        self.monitor_timer.start(10000)
        self.initial_probe = QTimer(self)
        self.initial_probe.setSingleShot(True)
        self.initial_probe.timeout.connect(self.check_archives)
        self.initial_probe.start(0)
        return page

    def current_archive(self):
        item = self.storage_list.currentItem()
        return self.archives.get(item.data(0, USER_ROLE)) if item else None

    def reload_storages(self, select=None):
        current = self.current_archive()
        if select is None and current:
            select = current["id"]
        self.archives = {r["id"]: r for r in storages(self.db)}
        tree = self.storage_list
        tree.blockSignals(True)
        tree.clear()
        for key, row in self.archives.items():
            mode = MODES[row["mode"]]
            if row["mode"] == "interval":
                mode = f"Каждые {row['minutes']} мин"
            item = QTreeWidgetItem(
                tree, [row["root"], str(row["indexed"]), "", mode, row["local_scan"] or "—"]
            )
            item.setData(0, USER_ROLE, key)
            item.setToolTip(0, row["root"])
            item.setToolTip(4, "Местное время")
            if key == select:
                tree.setCurrentItem(item)
        if not tree.currentItem() and self.archives:
            tree.setCurrentItem(tree.topLevelItem(0))
        tree.blockSignals(False)
        self.storage_selected()
        self.update_states()
        self.rebuild_scope()

    def update_states(self):
        for i, (key, row) in enumerate(self.archives.items()):
            online = self.schedule.online.get(key)
            state = {True: "Подключено", False: "Недоступно", None: "Проверка…"}[online]
            if not row["enabled"]:
                state = "Отключено"
            elif key in self.schedule.pending:
                state = "В очереди"
            elif getattr(self.thread, "row", None) and self.thread.row["id"] == key:
                state = "Индексация…"
            self.storage_list.topLevelItem(i).setText(2, state)

    def storage_selected(self):
        row = self.current_archive()
        self.folder_input.setText(row["root"] if row else "")
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(row["mode"]) if row else -1)
        self.minutes.blockSignals(True)
        self.minutes.setValue(row["minutes"] if row else 15)
        self.minutes.blockSignals(False)
        self.toggle_button.setText("Подключить" if row and not row["enabled"] else "Отключить")
        self.hint.setText(
            "Первый обход запустите кнопкой «Индексировать». Затем выбранный режим работает "
            "при открытом приложении."
            if not row or not row["last_scan"]
            else "Настройки сохраняются отдельно для каждой папки. Отключение сохраняет индекс и разметку."
        )
        self.update_storage_controls(self.thread is None)

    def update_storage_controls(self, idle):
        row = self.current_archive()
        self.choose_button.setEnabled(idle)
        for widget in (
            self.move_button,
            self.forget_button,
            self.toggle_button,
            self.mode_combo,
            self.minutes,
        ):
            widget.setEnabled(idle and row is not None)
        self.minutes.setVisible(bool(row and row["mode"] == "interval"))
        self.scan_button.setEnabled(idle and bool(row and row["enabled"]))

    def register_folder(self, folder):
        try:
            key = add_storage(self.db, Path(folder))
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.error(exc)
            return
        self.schedule.online[key] = True
        self.reload_storages(key)
        self.show_search_results()
        return key

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Добавить хранилище")
        if folder:
            self.register_folder(folder)

    def move_folder(self):
        row = self.current_archive()
        folder = QFileDialog.getExistingDirectory(self, "Новое расположение того же архива")
        if folder and row and not self.thread:
            self.moving = row["id"]
            self.launch_move(row["id"], Path(folder))

    def save_mode(self, *args, toggle=False):
        row = self.current_archive()
        if not row or self.thread or self.closed:
            return
        mode, minutes = self.mode_combo.currentData(), self.minutes.value()
        if not toggle and (mode, minutes) == (row["mode"], row["minutes"]):
            return
        key = row["id"]
        try:
            configure_storage(
                self.db, key, enabled=bool(row["enabled"]) != toggle, mode=mode, minutes=minutes
            )
            self.schedule.reset(key)
            if not toggle and mode == "startup":
                self.schedule.started.add(key)
        except (ValueError, sqlite3.Error) as exc:
            self.error(exc)
        self.reload_storages(key)

    def toggle_storage(self):
        self.save_mode(toggle=True)

    def forget_storage(self):
        row = self.current_archive()
        if not row:
            return
        answer = QMessageBox.question(
            self,
            "Удалить хранилище из списка?",
            f"Удалить индекс и разметку папки «{row['root']}»?\nФайлы, карточки и эталоны сохранятся.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes and not self.thread:
            try:
                remove_storage(self.db, row["id"])
            except sqlite3.Error as exc:
                self.error(exc)
                return
            self.schedule.reset(row["id"])
            self.reload_storages()
            self.refresh_review()
            self.show_search_results()

    def start_scan(self):
        if self.thread:
            return
        raw = self.folder_input.text()
        if not raw.strip():
            self.error("Укажите существующую папку с фотографиями.")
            return
        row = self.current_archive()
        if not row or raw != row["root"]:
            key = self.register_folder(raw)
            row = self.archives.get(key)
        if row and row["enabled"]:
            self.schedule.pending.pop(row["id"], None)
            self.launch_scan(row, False)
            self.update_states()

    def check_archives(self):
        if self.closed or self.probe or self.thread:
            return
        self.run_pending()
        rows = [dict(r) for r in self.archives.values() if r["enabled"]]
        if rows and not self.thread:
            self.probe = ArchiveProbe(rows)
            self.probe.finished.connect(self.probe_finished)
            self.probe.start()

    def probe_finished(self):
        probe, self.probe = self.probe, None
        probe.deleteLater()
        if self.closed:
            self.close()
            return
        if self.thread:
            return
        for row in probe.rows:
            key = row["id"]
            if key in probe.results and key in self.archives and dict(self.archives[key]) == row:
                self.schedule.observe(row, *probe.results[key])
        self.run_pending()
        self.update_states()

    def run_pending(self):
        if self.closed or self.thread or QApplication.activeModalWidget():
            return
        while self.schedule.pending:
            key = next(iter(self.schedule.pending))
            del self.schedule.pending[key]
            row = self.archives.get(key)
            if row and row["enabled"]:
                self.launch_scan(row, True)
                self.update_states()
                return

    def update_progress(self, number, total, path):
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(number)
        self.scan_status.setText(f"{number} / {total}: {path}")

    def scan_done(self, stats, folder):
        done = stats["indexed"] + stats["skipped"] + stats["errors"]
        state = "Остановлено" if done < stats["total"] else "Готово"
        self.progress.setRange(0, max(1, stats["total"]))
        self.progress.setValue(done)
        self.scan_status.setText(
            f"{folder} — {state}. Обработано {done} из {stats['total']}. "
            f"Проиндексировано {stats['indexed']}, пропущено {stats['skipped']}, "
            f"ошибок {stats['errors']}. Найдено лиц в обработанных файлах — {stats['faces']}."
        )
