#!/usr/bin/env python3
"""C1 regression: a calibrated particle slider converts with its searched alpha.

Stdlib only; run with `python3 tests/test_particle_slider_calibration.py`.
"""

import json
import logging
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from particle_slider_calibration import searched_alpha, write_calibration  # noqa: E402


class FakeWriter:
    def __init__(self):
        self.kv = {}

    def add_float32(self, key, value):
        self.kv[key] = ("f32", value)

    def add_string(self, key, value):
        self.kv[key] = ("str", value)


def detail(confirmation="mixed"):
    return {"format": "alpha-calibration-v1", "method": "fit-sweep+ranking", "gain": 0.68,
            "intact": True, "confirmation": confirmation, "sweep": [[1.0, 0.27], [3.03125, 0.68]]}


class Calibration(unittest.TestCase):
    def test_calibrated_writes_alpha_searched_and_default(self):
        writer = FakeWriter()
        default = write_calibration(writer, {"alpha": 3.03125, "alpha_detail": detail()},
                                    "slider.safetensors", legacy_default=1.0)
        self.assertEqual(default, 3.03125)
        self.assertEqual(writer.kv["particle_slider.alpha_searched"], ("f32", 3.03125))
        self.assertEqual(writer.kv["particle_slider.alpha_confirmation"], ("str", "mixed"))
        self.assertEqual(json.loads(writer.kv["particle_slider.alpha_detail"][1])["gain"], 0.68)

    def test_legacy_warns_and_keeps_raw_default(self):
        writer = FakeWriter()
        with self.assertLogs("particle_slider_calibration", logging.WARNING) as logs:
            default = write_calibration(writer, {"alpha": 1.25}, "trained.safetensors",
                                        legacy_default=1.25)
        self.assertEqual(default, 1.25)
        self.assertNotIn("particle_slider.alpha_searched", writer.kv)
        self.assertTrue(any("UNCALIBRATED" in line for line in logs.output))

    def test_invalid_record_refused(self):
        for record in ({"alpha": 0, "alpha_detail": detail()},
                       {"alpha": 2.0, "alpha_detail": dict(detail(), format="v0")},
                       {"alpha": 2.0, "alpha_detail": dict(detail(), confirmation="maybe")},
                       {"alpha": True, "alpha_detail": detail()}):
            with self.assertRaises(ValueError):
                searched_alpha(record)


if __name__ == "__main__":
    unittest.main()
