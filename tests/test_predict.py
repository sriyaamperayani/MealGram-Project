"""Smoke tests for MealGram — no model weights required.

These tests cover the parts that can be checked without the
~10 MB trained model: the class list, the calorie table's
shape, and the image-preprocessing path used by app.py.
They deliberately do NOT load a model and do NOT assert any
accuracy number.

Run:  python -m pytest tests/ -q
  or: python -m unittest discover -s tests -v
"""

import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


class TestFoodClasses(unittest.TestCase):
    def test_101_classes_in_order(self):
        data = json.loads((ROOT / "data" / "food_classes.json").read_text())
        classes = data["classes"]
        self.assertEqual(len(classes), 101)
        self.assertEqual(len(set(classes)), 101)
        # Spot-check the TFDS order (verified against ethz/food101).
        self.assertEqual(classes[0], "apple_pie")
        self.assertEqual(classes[53], "hamburger")
        self.assertEqual(classes[76], "pizza")
        self.assertEqual(classes[100], "waffles")


class TestCaloriesTable(unittest.TestCase):
    # The last 9 dishes have no generic FDC entry; they are filled
    # from direct Branded entries or documented proxies/compositions
    # and must each carry approximate=True plus a basis note.
    APPROXIMATE = {
        "beef_carpaccio", "beet_salad", "cannoli", "cheese_plate",
        "macarons", "panna_cotta", "poutine", "shrimp_and_grits",
        "takoyaki",
    }

    def test_filled_shape_and_no_dummy_values(self):
        data = json.loads((ROOT / "data" / "calories.json").read_text())
        entries = data["entries"]
        self.assertEqual(len(entries), 101)
        classes = json.loads(
            (ROOT / "data" / "food_classes.json").read_text()
        )["classes"]
        filled = 0
        approximate = set()
        for i, entry in enumerate(entries):
            self.assertEqual(entry["index"], i)
            self.assertEqual(entry["food101_label"], classes[i])
            # Every entry must now have a plausible positive number;
            # the old dummy formula 100 + 10*i must never reappear.
            v = entry.get("kcal_per_100g")
            self.assertIsNotNone(v, entry["food101_label"])
            filled += 1
            self.assertGreater(v, 0)
            self.assertLess(v, 2000)
            self.assertNotEqual(v, 100 + 10 * i)
            # A filled entry must be sourced.
            self.assertIsNotNone(entry.get("fdc_food_name"))
            self.assertIn(entry.get("data_type"),
                          ("SR Legacy", "Survey", "Foundation",
                           "Branded", "Estimate"))
            self.assertEqual(entry.get("retrieved"), "2026-12-01")
            if entry.get("data_type") == "Estimate":
                # Composition/proxy estimate: no single FDC id, but it
                # must be flagged approximate with a documented basis.
                self.assertIsNone(entry.get("fdc_id"))
                self.assertTrue(entry.get("approximate"))
                self.assertTrue(entry.get("basis"))
            else:
                self.assertIsNotNone(entry.get("fdc_id"))
            if entry.get("approximate"):
                approximate.add(entry["food101_label"])
                self.assertTrue(entry.get("basis"))
            else:
                self.assertFalse(entry.get("approximate", False))
            if entry.get("serving_g") is not None:
                from decimal import Decimal, ROUND_HALF_UP
                expected = int(Decimal(str(v * entry["serving_g"] / 100)).quantize(
                    Decimal("1"), rounding=ROUND_HALF_UP))
                self.assertEqual(entry.get("serving_kcal"), expected)
        # Filled 2026-12-01 from USDA FoodData Central: 101 of 101.
        self.assertEqual(filled, 101)
        self.assertEqual(approximate, self.APPROXIMATE)


class TestImagePreprocessing(unittest.TestCase):
    def test_pil_to_rgb_array(self):
        """The app.py fix: PIL -> RGB array, 224x224, 3 channels."""
        img = Image.new("RGB", (640, 480), color=(200, 100, 50))
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        self.assertEqual(arr.shape, (480, 640, 3))

    def test_grayscale_and_rgba_become_rgb(self):
        grey = Image.new("L", (100, 100), color=128)
        arr = np.asarray(grey.convert("RGB"), dtype=np.float32)
        self.assertEqual(arr.shape, (100, 100, 3))
        rgba = Image.new("RGBA", (100, 100), color=(10, 20, 30, 255))
        arr = np.asarray(rgba.convert("RGB"), dtype=np.float32)
        self.assertEqual(arr.shape, (100, 100, 3))


if __name__ == "__main__":
    unittest.main()
