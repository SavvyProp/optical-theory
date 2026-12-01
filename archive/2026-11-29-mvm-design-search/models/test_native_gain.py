"""Check native optical gain margins, amplifier loading, and electrical units."""
import math
import unittest

from native_gain import assess_native_gain, validate_gain_budgets
from loaded_tradeoffs import capacity_nominees, review_front


class NativeGainTest(unittest.TestCase):
    def setUp(self):
        self.record = dict(
            experiment="hankel-full", width=8, source="illustrative loaded eight-tooth budget",
            preamp_gain_db=-3., available_gain_db=3.,
            required_peak_output_mw=4., linear_output_limit_mw=8.,
            restoration_wall_mw=8., rate_gvec_s=2.,
        )

    def assess(self, **changes):
        record = dict(self.record, **changes)
        validate_gain_budgets([record])
        return assess_native_gain([record], record["experiment"], record["width"])

    def test_loaded_unity_and_wall_energy(self):
        budget = self.assess()
        self.assertEqual(budget["status"], "meets_gain_budget")
        self.assertTrue(budget["meets_gain_budget"])
        self.assertAlmostEqual(budget["required_restoration_db"], 3.)
        self.assertAlmostEqual(budget["gain_margin_db"], 0.)
        self.assertAlmostEqual(budget["linear_output_margin_db"], 10 * math.log10(2))
        self.assertAlmostEqual(budget["operating_net_gain_db"], 0.)
        # 8 mW at 2 Gvector/s is 4 pJ/vector, split over 8^2 useful MACs.
        self.assertAlmostEqual(budget["restoration_fj_per_mac"], 62.5)

    def test_available_headroom_preserves_native_scale(self):
        budget = self.assess(available_gain_db=6.)
        self.assertTrue(budget["meets_gain_budget"])
        self.assertAlmostEqual(budget["gain_margin_db"], 3.)
        self.assertAlmostEqual(budget["operating_net_gain_db"], 0.)

    def test_gain_shortfall_is_a_tradeoff_even_when_rms_also_needs_work(self):
        row=dict(kind="search", config=dict(width=64,resident=True,slope=4),area_complete=True,
                 area_mm2=70.32,rate_gvec_s=.833,energy_fj_mac_worst_stage=9.57,
                 two_stage_relative_field_rms=.14,minimum_projection_gain_db=-.088)
        strict=dict(row,energy_fj_mac_worst_stage=26.,two_stage_relative_field_rms=.09,
                    minimum_projection_gain_db=.02)
        worse=dict(row,minimum_projection_gain_db=-.20)
        self.assertEqual(review_front([strict,worse,row,dict(row,area_complete=False),
                                       dict(row,area_mm2=100.)]),[strict,row])

    def test_widest_loaded_candidate_and_widest_passing_candidate_both_get_a_holdout(self):
        def probe(width, area, passed):
            return dict(id=str(width), config=dict(width=width), area_complete=True, area_mm2=area,
                        rate_gvec_s=1., fits_sampled_targets=passed, two_stage_relative_field_rms=.08,
                        energy_fj_mac_worst_stage=8.)

        entries = [probe(16, 1., True), probe(64, 50., True), probe(96, 70., False),
                   dict(probe(128, 40., True), area_complete=False)]
        self.assertEqual([r["id"] for r in capacity_nominees(entries)], ["64", "96"])

    def test_insufficient_gain_and_saturation(self):
        weak = self.assess(available_gain_db=2.)
        self.assertEqual(weak["status"], "insufficient_gain")
        self.assertFalse(weak["meets_gain_budget"])
        self.assertAlmostEqual(weak["gain_margin_db"], -1.)
        self.assertEqual(weak["gain_shortfall_db"], 1.)

        saturated = self.assess(linear_output_limit_mw=2.)
        self.assertEqual(saturated["status"], "saturated")
        self.assertFalse(saturated["meets_gain_budget"])
        self.assertAlmostEqual(saturated["linear_output_margin_db"], 10 * math.log10(.5))

    def test_unity_path_without_additional_amplification(self):
        budget = self.assess(preamp_gain_db=0., available_gain_db=0., restoration_wall_mw=0.)
        self.assertTrue(budget["meets_gain_budget"])
        self.assertAlmostEqual(budget["required_restoration_db"], 0.)
        self.assertAlmostEqual(budget["restoration_fj_per_mac"], 0.)
        lossy = self.assess(preamp_gain_db=-6., available_gain_db=0., restoration_wall_mw=0.)
        self.assertEqual(lossy["status"], "insufficient_gain")
        self.assertEqual(lossy["required_restoration_db"], 6.)

    def test_noise_limited_identity_depth(self):
        self.assertEqual(self.assess(independent_added_field_rms=.05)["identity_depth_at_10pct_rms"], 4)
        self.assertIsNone(self.assess()["identity_depth_at_10pct_rms"])
        insufficient = self.assess(available_gain_db=2., independent_added_field_rms=.05)
        self.assertIsNone(insufficient["identity_depth_at_10pct_rms"])

    def test_missing_width_or_experiment_leaves_gain_unverified(self):
        for experiment, width in [("hankel-full", 16), ("circulant-full-optical-fold", 8)]:
            with self.subTest(experiment=experiment, width=width):
                result = assess_native_gain([self.record], experiment, width)
                self.assertEqual(result["status"], "unverified")
                self.assertFalse(result["meets_gain_budget"])

    def test_invalid_and_duplicate_evidence(self):
        incomplete = self.record.copy()
        del incomplete["linear_output_limit_mw"]
        for invalid in [
            [self.record, self.record.copy()], [incomplete],
            [dict(self.record, rate_gvec_s=0.)],
            [dict(self.record, preamp_gain_db=float("nan"))],
            [dict(self.record, linear_output_limit_mw=float("inf"))],
            [dict(self.record, restoration_wall_mw=-1.)],
            [dict(self.record, restoration_wall_mw=0.)],
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_gain_budgets(invalid)


if __name__ == "__main__":
    unittest.main()
