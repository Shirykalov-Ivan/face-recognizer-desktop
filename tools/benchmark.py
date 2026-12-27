"""Measure end-to-end identification and incremental indexing on labeled folders."""

import argparse
import platform
import shutil
import tempfile
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from face_app.core import (
    IMAGE_SUFFIXES,
    SUGGESTION_THRESHOLD,
    FaceEngine,
    add_employee,
    add_reference,
    open_db,
    scan_archive,
    unreviewed_faces,
)


def split_dataset(root, archive, count):
    """Use the first N portraits in each directory as references, never as probes."""
    gallery = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda p: (int(p.stem) if p.stem.isdecimal() else float("inf"), p.name),
        )
        if not images:
            continue
        if len(images) <= count:
            raise ValueError(f"{folder.name}: не хватает снимков для проверки.")
        gallery[folder.name] = images[:count]
        target = archive / folder.name
        target.mkdir()
        for photo in images[count:]:
            shutil.copyfile(photo, target / photo.name)
    if len(gallery) < 2:
        raise ValueError("Нужны папки с портретами как минимум двух разных людей.")
    return gallery


def evaluate(engine, gallery, archive, path):
    with closing(open_db(path)) as db:
        people = {}
        for label, references in gallery.items():
            employee = add_employee(db, f"ID {len(people) + 1}")
            people[label] = employee
            for ref in references:
                add_reference(db, engine, employee, ref)

        start = perf_counter()
        stats = scan_archive(db, engine, archive)
        elapsed = perf_counter() - start
        start = perf_counter()
        repeat = scan_archive(db, engine, archive)
        repeat_elapsed = perf_counter() - start
        if stats["errors"] or repeat["skipped"] != stats["total"]:
            raise ValueError("Архив не прочитан полностью или изменился во время проверки.")

        matches = {}
        for row in unreviewed_faces(db, limit=None):
            matches.setdefault(Path(row["path"]), []).append(row["employee_id"])
        correct = wrong = 0
        for photo, ids in matches.items():
            if len(ids) != 1 or ids[0] is None:
                continue
            if ids[0] == people[photo.parent.name]:
                correct += 1
            else:
                wrong += 1
        return (correct, wrong, stats["total"]), elapsed, repeat_elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Одна подпапка на человека, один человек на фото")
    parser.add_argument("--references", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1 or args.references < 1:
        parser.error("Число прогонов и эталонов должно быть положительным.")
    with tempfile.TemporaryDirectory() as work:
        archive = Path(work) / "archive"
        archive.mkdir()
        try:
            gallery = split_dataset(args.dataset, archive, args.references)
            engine = FaceEngine(Path(__file__).resolve().parents[1] / "models")
            runs = [evaluate(engine, gallery, archive, Path(work) / f"{n}.sqlite3") for n in range(args.runs)]
        except (ValueError, OSError, cv2.error) as exc:
            parser.error(str(exc))
    if len({counts for counts, _, _ in runs}) != 1:
        parser.error("Результаты распознавания различаются между прогонами.")
    correct, wrong, total = runs[0][0]
    elapsed = median(t for _, t, _ in runs)
    print(f"Python {platform.python_version()}, OpenCV {cv2.__version__}, NumPy {np.__version__}")
    print(f"Людей: {len(gallery)}, эталонов на человека: {args.references}, порог: {SUGGESTION_THRESHOLD}")
    print(
        f"Верно: {correct}/{total} ({correct / total:.2%}), ошибочно: {wrong}, без ответа: {total - correct - wrong}"
    )
    print(f"Медиана за {args.runs} прогона: {elapsed:.3f} с ({total / elapsed:.2f} фото/с)")
    print(f"Повторный обход: {median(t for _, _, t in runs):.4f} с")


if __name__ == "__main__":
    main()
