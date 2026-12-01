"""Regression checks for physical coordinate order, full-field DFG, and objective reporting."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from spatial_wdm_search import (_apply_to_full_spectrum, _publish, _transfer, compare_on_targets,
                                screen_native_port, spatial_matrix_capacity)


class SpatialWDMTest(unittest.TestCase):
    def test_cross_mode_and_tooth_permutation(self):
        modes, k = 4, 3
        n = modes*k
        couplings = np.roll(np.eye(n), 5, axis=0)
        couplings[::2] *= -1
        inverse = couplings.T
        for p in (1, 3):
            checks = compare_on_targets(couplings, inverse, modes, p)
            self.assertTrue(checks["complex_field_pass"])
            self.assertLess(checks["exterior_max_abs"], 1e-12)
            self.assertTrue(compare_on_targets(couplings*0., inverse, modes, p)["complex_field_pass"])

    def test_second_stage_conjugates_and_converts_incident_exterior(self):
        # An input at j = -1 sees the phase of native tooth K-1 on every visit.
        # In this sparse program row 0 weights that native tooth on another rail.
        # The exterior input therefore generates idler K on the opposite rail,
        # one step above its native band. A native-only cascade loses this term.
        k = 4
        matrix = np.zeros((2*k, 2*k))
        matrix[k, k-1] = -2
        raw = _transfer(matrix, 2, 2)
        incident = np.zeros((2, 3*k-2, 1), complex)
        incident[0, k-2, 0] = 1+3j
        output = _apply_to_full_spectrum(raw, incident)
        want = np.zeros_like(output)
        want[1, (2*k-2)+k, 0] = -2+6j
        np.testing.assert_allclose(output, want, atol=1e-12)

    def test_spectral_limit_counts_distinct_frequencies_per_guide(self):
        r = screen_native_port(128, 8, 16, parallel_guides=4, tooth_cap=31)
        self.assertEqual(r["pump_frequency_union_teeth"], 31)
        self.assertEqual(r["simultaneous_independent_pump_spectra"], 32)
        self.assertEqual(r["installed_guide_frequency_pairs"], 32*31)
        self.assertTrue(r["within_pump_budget"])
        self.assertTrue(r["complex_field_pass"])
        self.assertFalse(r["area"]["area_complete"])
        self.assertGreater(r["area"]["area_lower_bound_mm2"], 100)
        self.assertGreater(r["density"]["useful_tops_per_mm2"], 0)
        self.assertEqual([p["copies"] for p in r["density"]["fixed_area"]], [0, 0])
        self.assertIsNone(r["energy_fj_per_mac"])
        self.assertFalse(screen_native_port(16, 2, 8, tooth_cap=14)["within_pump_budget"])
        self.assertIsNone(screen_native_port(16, 2, 8, slot_ps=40.)["density"])
        with self.assertRaises(ValueError):
            screen_native_port(16, 4, 3)

    def test_atomic_results_preserve_other_publishers(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "spatial.json"
            _publish(path, {"value": 1}, if_absent=True)
            _publish(path, {"value": 2}, if_absent=True)
            self.assertEqual(json.loads(path.read_text())["value"], 1)
            _publish(path, {"value": 3})
            self.assertEqual(json.loads(path.read_text())["value"], 3)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_single_matrix_capacity_requires_one_eligible_layout(self):
        small = screen_native_port(8, 1, 8)
        large = screen_native_port(32, 4, 8)
        over_pump = screen_native_port(64, 4, 16, tooth_cap=15)
        too_fast = screen_native_port(64, 4, 16, slot_ps=40.)
        bad_transfer = dict(screen_native_port(64, 4, 16), complex_field_pass=False)
        rows = [small, large, over_pump, too_fast, bad_transfer]
        # The intermediate budget fits three small replicas, each still an 8×8 matrix.
        area = small["area"]["area_lower_bound_mm2"]
        budget = [area/2, 3*area, large["area"]["area_lower_bound_mm2"]]
        none, several, exact = spatial_matrix_capacity(rows, budget)
        self.assertTrue(all(x["complete_layout"] is None for x in (none, several, exact)))
        self.assertIsNone(none["site_floor_only"])
        self.assertEqual(several["site_floor_only"]["independent_coefficients"], 8**2)
        chosen = exact["site_floor_only"]
        self.assertEqual((chosen["width"], chosen["independent_coefficients"], chosen["row_index"]), (32, 32**2, 1))
        self.assertEqual(chosen["rate_gvec_s"], large["schedule"]["rate_gvec_s"])
        self.assertIsNone(spatial_matrix_capacity([over_pump, too_fast, bad_transfer], [100.])[0]["site_floor_only"])


if __name__ == "__main__":
    unittest.main()
