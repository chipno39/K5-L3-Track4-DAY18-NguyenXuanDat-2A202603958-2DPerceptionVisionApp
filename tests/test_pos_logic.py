"""Unit test cho logic nghiệp vụ POS Circle K (src/pos_logic.py)."""
from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pos_logic import Detection, TemporalStabilizer, build_checkout, load_catalog, match_predictions


class TestCKPosLogic(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_catalog(ROOT / "configs" / "ck_catalog.json")

    def test_combo_discount_and_review_band(self) -> None:
        dets = [
            Detection(0, "hot_dog", 0.88, (100, 100, 220, 200)),  # 25k (food)
            Detection(5, "juice", 0.76, (250, 100, 350, 250)),    # 22k (drink)
            Detection(1, "doughnut", 0.35, (380, 100, 460, 180)), # uncertain review band
        ]
        res = build_checkout(dets, self.catalog, conf_main=0.50, conf_review=0.30, img_size=(640, 480))
        self.assertEqual(res.subtotal, 47000)
        self.assertEqual(res.combo_count, 1)
        self.assertEqual(res.combo_discount, 5000)
        self.assertEqual(res.total, 42000)
        self.assertTrue(res.needs_cashier_check)
        self.assertEqual(len(res.review_needed), 1)

    def test_roi_filters_outside_tray(self) -> None:
        dets = [
            Detection(0, "hot_dog", 0.90, (200, 200, 300, 300)),  # center (0.39, 0.52) -> inside
            Detection(5, "juice", 0.90, (0, 0, 40, 40)),          # center (0.03, 0.04) -> outside
        ]
        res = build_checkout(
            dets,
            self.catalog,
            conf_main=0.50,
            img_size=(640, 480),
            roi_norm=(0.10, 0.10, 0.90, 0.90),
        )
        self.assertEqual(len(res.confirmed), 1)
        self.assertEqual(len(res.ignored_outside_roi), 1)
        self.assertEqual(res.total, 25000)

    def test_temporal_stabilizer_filters_flicker(self) -> None:
        stab = TemporalStabilizer(window=5, stable_frames=3)
        frames = [
            Counter({"hot_dog": 1}),
            Counter({"hot_dog": 1}),
            Counter({"hot_dog": 1, "cookie": 1}),  # 1-frame flicker FP
            Counter({"hot_dog": 1}),
            Counter({"hot_dog": 1}),
        ]
        locked = False
        smoothed = {}
        for f in frames:
            smoothed, locked, _streak = stab.update(f)
        self.assertTrue(locked)
        self.assertEqual(smoothed, {"hot_dog": 1})

    def test_match_predictions(self) -> None:
        gt = [(0, (0, 0, 100, 100)), (1, (200, 200, 300, 300))]
        pred = [(0, 0.9, (5, 5, 100, 100)), (0, 0.6, (400, 400, 450, 450))]
        m = match_predictions(gt, pred, iou_thresh=0.5)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 1)
        self.assertEqual(m["fn"], 1)


if __name__ == "__main__":
    unittest.main()
