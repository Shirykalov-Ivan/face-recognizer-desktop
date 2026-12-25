"""Prepare and open a separate demo database with the local ORL test pool."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_app.core import FaceEngine, add_employee, add_reference, normalize_name, open_db, scan_archive

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo_data"
DB_PATH = DEMO / "demo_index.sqlite3"


def demo_people():
    for subject in range(1, 41):
        name = f"Участник {subject:02d}"
        for photo in (1, 2):
            yield name, DEMO / "references" / f"subject_{subject:02d}_ref_{photo:02d}.pgm"


def prepare_demo():
    people = list(demo_people())
    archive_photos = [
        DEMO / "archive" / f"subject_{subject:02d}_photo_{photo:02d}.pgm"
        for subject in range(1, 41)
        for photo in range(3, 11)
    ]
    if any(not path.is_file() for _, path in people) or any(not path.is_file() for path in archive_photos):
        raise FileNotFoundError(
            "Тестовые фото ORL ещё не подготовлены. Запустите: "
            "python demo_data/setup_orl.py (или передайте --archive /путь/att_faces.zip)."
        )
    engine = FaceEngine(ROOT / "models")
    db = open_db(DB_PATH)
    try:
        for name, reference in people:
            record = db.execute(
                "SELECT id FROM employees WHERE search_name=?", (normalize_name(name),)
            ).fetchone()
            employee_id = record["id"] if record else add_employee(db, name)
            already_added = db.execute(
                "SELECT 1 FROM reference_photos WHERE employee_id=? AND path=?",
                (employee_id, str(reference.resolve())),
            ).fetchone()
            if not already_added:
                add_reference(db, engine, employee_id, reference)
        return scan_archive(db, engine, DEMO / "archive")
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Создать индекс без запуска окна")
    args = parser.parse_args()
    try:
        stats = prepare_demo()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Демо-база:", DB_PATH)
    print("Индексация:", stats)
    if args.prepare_only:
        return int(stats["errors"] > 0)

    from PySide6.QtWidgets import QApplication

    from face_app.gui import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("EmployeePhotoSearchDemo")
    window = MainWindow(DB_PATH)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
