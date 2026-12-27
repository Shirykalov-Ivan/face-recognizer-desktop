"""Shared formatting for the four main window tabs."""

from PySide6.QtCore import Qt

USER_ROLE = Qt.ItemDataRole.UserRole


def person_label(name, employee_id):
    return f"{name}  ·  №{employee_id}"


def score_label(row):
    return f" ({row['score']:.2f})" if row["score"] is not None else ""
