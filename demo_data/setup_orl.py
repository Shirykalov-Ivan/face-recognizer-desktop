"""Copy original ORL/AT&T face images into a local test pool without altering them."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

SOURCE_URL = "https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip"
SOURCE_SHA256 = "509d763bd2276aa054d260d7f1000e8be212738134f2f83d8ff13bc2adf1c8ec"
DEMO = Path(__file__).resolve().parent


def setup(archive: Path | None = None) -> tuple[int, int]:
    if archive is None:
        with urlopen(SOURCE_URL, timeout=60) as response:
            data = response.read()
    else:
        data = archive.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"SHA-256 архива не совпадает: {digest}")

    created = existing = 0
    with ZipFile(io.BytesIO(data)) as source:
        for subject in range(1, 41):
            for photo in range(1, 11):
                raw = source.read(f"s{subject}/{photo}.pgm")
                if photo <= 2:
                    dest = DEMO / "references" / f"subject_{subject:02d}_ref_{photo:02d}.pgm"
                else:
                    dest = DEMO / "archive" / f"subject_{subject:02d}_photo_{photo:02d}.pgm"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    if dest.read_bytes() != raw:
                        raise FileExistsError(f"Существующий файл отличается от исходного ORL: {dest}")
                    existing += 1
                    continue
                with dest.open("xb") as output:
                    output.write(raw)
                created += 1
    return created, existing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Ранее скачанный оригинальный att_faces.zip")
    args = parser.parse_args()
    created, existing = setup(args.archive)
    print(f"ORL: записано {created}, уже было {existing}; всего {created + existing} фото (40 участников).")
