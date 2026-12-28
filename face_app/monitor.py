"""Poll removable and network archives outside the UI thread."""

from pathlib import Path
from time import monotonic

from PySide6.QtCore import QThread

from .core import archive_snapshot


def signature(snapshot):
    # A transient fingerprint for change notifications, never for verifying a move.
    return hash(frozenset(snapshot.items()))


class ArchiveProbe(QThread):
    def __init__(self, rows):
        super().__init__()
        self.rows = rows
        self.results = {}

    def run(self):
        for row in self.rows:
            if self.isInterruptionRequested():
                return
            root = Path(row["root"])
            try:
                available = root.is_dir()
                mark = None
                if available and row["last_scan"] and row["mode"] == "watch":
                    files = archive_snapshot(root, self.isInterruptionRequested)
                    if files is None:
                        return
                    mark = signature(files)
            except OSError:
                available, mark = False, None
            self.results[row["id"]] = available, mark


class Schedule:
    """One pending job per root, in order of arrival."""

    def __init__(self):
        self.online = {}
        self.marks = {}
        self.deadlines = {}
        self.pending = {}
        self.started = set()

    def reset(self, key):
        self.pending.pop(key, None)
        self.online.pop(key, None)
        self.marks.pop(key, None)
        self.deadlines.pop(key, None)
        self.started.discard(key)

    def observe(self, row, available, mark):
        key = row["id"]
        connected = not self.online.get(key)
        self.online[key] = available
        if not available or not row["enabled"] or not row["last_scan"]:
            self.pending.pop(key, None)
            return
        mode = row["mode"]
        now = monotonic()
        if mode == "interval":
            self.deadlines.setdefault(key, now + row["minutes"] * 60)
        if (
            (mode == "startup" and key not in self.started)
            or (mode == "connect" and connected)
            or (mode == "interval" and now >= self.deadlines[key])
            or (
                mode == "watch"
                and (connected or mark != self.marks.get(key) or now >= self.deadlines.get(key, 0))
            )
        ):
            self.pending[key] = None
            self.record(row, mark)

    def record(self, row, mark):
        key = row["id"]
        self.started.add(key)
        self.marks[key] = mark
        self.deadlines[key] = monotonic() + (row["minutes"] if row["mode"] == "interval" else 15) * 60
