"""Tests for real-image evaluation dataset sampling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evaluation_common import sample_labeled_images


class SampleLabeledImagesTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset = Path(self.temp_dir.name)
        for label in ("A", "B"):
            class_dir = self.dataset / label / "nested"
            class_dir.mkdir(parents=True)
            for index in range(6):
                (class_dir / f"color_{index:04d}.png").touch()
                (class_dir / f"depth_{index:04d}.png").touch()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_selects_balanced_color_images_deterministically(self):
        first = sample_labeled_images(self.dataset, 6, seed=7)
        second = sample_labeled_images(self.dataset, 6, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        self.assertEqual(
            {label: sum(sample_label == label for sample_label, _ in first)
             for label in ("A", "B")},
            {"A": 3, "B": 3},
        )
        self.assertTrue(all(path.name.startswith("color_") for _, path in first))

    def test_zero_sample_count_selects_all_color_images(self):
        samples = sample_labeled_images(self.dataset, 0, seed=7)

        self.assertEqual(len(samples), 12)
        self.assertTrue(all(path.name.startswith("color_") for _, path in samples))


if __name__ == "__main__":
    unittest.main()
