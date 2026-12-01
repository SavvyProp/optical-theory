"""Regression checks for fixed-area throughput and the prepared-port optical boundary."""

from pathlib import Path
import json
import unittest

from multiplier_area import (FOURIER, area_status, assess_floorplan, estimate_trial_area,
                             fixed_area_metrics, fourier_area, matrix_capacity_by_budget)
from loaded_tradeoffs import review_front


class MultiplierAreaTests(unittest.TestCase):
    def test_incomplete_subtotals_never_qualify(self):
        row=estimate_trial_area(dict(architecture="SFG rows",guides=4,parts=dict(
            guides=4,pump_injection_ports=4,pump_rejection_filters=4,balanced_receivers=128,
            active_pump_controls=2048,calibration_settings=1024)))
        self.assertIsNone(row["area_mm2"])
        self.assertEqual(row["area_lower_bound_mm2"],8.)
        self.assertEqual(row["area_status"],"unverified")
        self.assertEqual(area_status(None,100),"unverified")
        self.assertEqual(area_status(101.),"estimated")

    def test_useful_density_and_whole_copies(self):
        m = fixed_area_metrics(4096, 1., 25.)
        self.assertAlmostEqual(m["useful_tops"], 8.192)
        self.assertAlmostEqual(m["useful_tops_per_mm2"], .32768)
        self.assertEqual([p["copies"] for p in m["fixed_area"]], [2, 4])
        self.assertAlmostEqual(m["fixed_area"][0]["useful_tops"], 16.384)
        decimal = fixed_area_metrics(1, 1., .1, budgets_mm2=[.3])
        self.assertEqual(decimal["fixed_area"][0]["copies"], 3)
        floor = fixed_area_metrics(128**2, 1., 80., area_complete=False)
        self.assertFalse(floor["area_complete"])
        small, large = floor["fixed_area"]
        self.assertEqual((small["copies"], small["unused_mm2"], small["useful_tops"]), (0,50.,0.))
        self.assertAlmostEqual(large["useful_tops_per_budget_mm2"], 32.768/100)
        self.assertEqual(large["unused_mm2"], 20.)
        unknown = fixed_area_metrics(4096, 1., None)
        self.assertIsNone(unknown["useful_tops_per_mm2"])
        self.assertFalse(unknown["area_complete"])
        self.assertIsNone(unknown["fixed_area"][0]["copies"])

    def test_oversized_density_leader_survives_packing_tradeoff(self):
        row = dict(config=dict(width=64,resident=True,slope=4.), kind="search", area_complete=True,
                   energy_fj_mac_worst_stage=8., two_stage_relative_field_rms=.1, minimum_projection_gain_db=0.)
        small = dict(row, area_mm2=40., rate_gvec_s=1.)
        large = dict(row, area_mm2=120., rate_gvec_s=4.)
        self.assertEqual(review_front([small,large]), [small,large])

    def test_largest_single_matrix_keeps_layout_evidence_and_ignores_copy_count(self):
        trials = [
            dict(width=16, area_mm2=1., area_complete=True, rate_gvec_s=5.),
            dict(width=64, area_mm2=50., area_complete=True, rate_gvec_s=.1),
            dict(width=128, area_mm2=75., area_complete=True, rate_gvec_s=.05),
            dict(width=128, area_mm2=74., area_complete=True, rate_gvec_s=.01),
            dict(width=128, area_mm2=74., area_complete=True, rate_gvec_s=.02),
            dict(width=256, area_mm2=48., area_complete=False),
            dict(width=512, area_mm2=None, area_complete=False),
        ]
        empty, small, large = matrix_capacity_by_budget(iter(trials), [.5, 50., 100.])
        self.assertIsNone(empty["complete_layout"])
        self.assertIsNone(empty["site_floor_only"])
        self.assertEqual(small["complete_layout"]["independent_coefficients"], 64**2)
        self.assertEqual(large["complete_layout"]["width"], 128)
        self.assertEqual(large["complete_layout"]["rate_gvec_s"], .02)
        self.assertEqual(small["site_floor_only"]["width"], 256)
        self.assertNotIn("independent_coefficients", trials[0])

    def test_full_ledger_reconciles(self):
        full=json.loads((FOURIER/"fourier64-footprint.json").read_text())["floorplans"]["nominal"]
        self.assertAlmostEqual(assess_floorplan(full)["area_mm2"],195.40343272605747)
        full["device_sites_mm2"]-=1
        with self.assertRaises(ValueError):
            assess_floorplan(full)

    def test_archived_two_branch_fresh_and_resident_areas(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("Scientific Python is required for the archived collision-checked calendars")
        for resident,expected in ((True,77.53827861827467),(False,51.28556734246158)):
            self.assertAlmostEqual(fourier_area(64,2,2500,5,resident)["area_mm2"],expected)
        self.assertAlmostEqual(fourier_area(64,8,1000)["area_mm2"],195.40343272605747)


if __name__=="__main__":
    unittest.main()
