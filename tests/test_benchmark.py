import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from tools.benchmark import evaluate, split_dataset


class BenchmarkTests(unittest.TestCase):
    def test_numeric_split_and_scoring_include_wrong_and_missing_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            archive = Path(tmp) / "archive"
            archive.mkdir()
            for label, sequence in {"a": [1, 1, 2], "b": [2, 0, 3]}.items():
                folder = root / label
                folder.mkdir(parents=True)
                for number, result in zip([2, 3, 10], sequence):
                    (folder / f"{number}.jpg").write_bytes(bytes([result]))

            gallery = split_dataset(root, archive, 1)
            self.assertEqual(gallery["a"], [root / "a" / "2.jpg"])
            self.assertFalse((archive / "a" / "2.jpg").exists())

            def extract(path):
                code = path.read_bytes()[0]
                if not code:
                    return []
                return [((1, 1, 30, 30), np.eye(3, dtype=np.float32)[code - 1])]

            engine = Mock()
            engine.extract.side_effect = extract
            counts, _, _ = evaluate(engine, gallery, archive, Path(tmp) / "index.sqlite3")
            # Four probes: one correct, one wrong, one undetected and one below threshold.
            self.assertEqual(counts, (1, 1, 4))
            self.assertEqual(engine.extract.call_count, 6)
