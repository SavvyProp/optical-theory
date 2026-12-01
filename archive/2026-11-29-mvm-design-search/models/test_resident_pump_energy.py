"""Check reusable pump accounting at weight updates, loop clocks and cold starts."""
import unittest

from resident_pump_energy import MVMCall, PumpRead, ReturnPath, evaluate


class ResidentPumpTest(unittest.TestCase):
    def test_finite_version_runs_include_final_partial_run(self):
        path = ReturnPath(0., launch_efficiency=.5, refill_efficiency=.25,
                          load_wall_pj=1., refill_wall_pj=.2)
        calls = [MVMCall(i, 100, 1., (PumpRead("W", v, 4., .9),))
                 for i, v in enumerate(("a", "a", "a", "b", "b"))]
        ledger = evaluate(calls, {"W": path})
        self.assertEqual((ledger["cold_loads"], ledger["reuse_reads"]), (2, 3))
        self.assertAlmostEqual(ledger["cold_launch_wall_pj"], 16.)
        self.assertAlmostEqual(ledger["refill_wall_pj"], 3*.4/.25)
        self.assertAlmostEqual(ledger["path_and_program_wall_pj"], 2+3*.2)
        self.assertAlmostEqual(ledger["total_wall_pj"], 28.4)
        self.assertAlmostEqual(ledger["wall_fj_per_mac"], 56.8)
        self.assertAlmostEqual(ledger["fresh_wall_fj_per_mac"], 100.)

    def test_interleaved_banks_charge_idle_trips_and_one_depletion(self):
        # Half the power survives each trip. Half the programmed field's
        # energy survives each read. A is out for two trips, B stays resident.
        path = ReturnPath(3.010299956639812, launch_efficiency=1., refill_efficiency=1.,
                          hold_wall_pj_per_trip=.1)
        a, b = PumpRead("A", 0, 8., .5), PumpRead("B", 0, 3., 1.)
        calls = [MVMCall(0, 100, 1., (a,)), MVMCall(1, 25, 2., (b,)),
                 MVMCall(2, 100, 1., (a,)), MVMCall(3, 25, 2., (b,))]
        ledger = evaluate(calls, {"A": path, "B": path})
        self.assertAlmostEqual(ledger["per_bank"]["A"]["recovered_optical_pj"], 1.)
        self.assertAlmostEqual(ledger["per_bank"]["B"]["recovered_optical_pj"], .75)
        self.assertAlmostEqual(ledger["return_trips"], 4)
        self.assertEqual(ledger["useful_macs"], 250)
        self.assertAlmostEqual(ledger["wall_fj_per_mac"], 1000*(22-1.75+.4+6)/250)

    def test_reference_survives_invalidation_and_cheap_cold_fallback(self):
        path = ReturnPath(0., launch_efficiency=1., refill_efficiency=1., max_idle_trips=2)
        expensive_hold = ReturnPath(0., launch_efficiency=1., hold_wall_pj_per_trip=20.)
        a, ref = PumpRead("W", 0, 2.), PumpRead("R", 0, 4.)
        calls = [MVMCall(t, 64, 2., (a, ref), ("W",) if t == 1 else ())
                 for t in (0, 1, 4)]
        ledger = evaluate(calls, {"W": path, "R": path})
        self.assertEqual(ledger["per_bank"]["W"]["cold_loads"], 3)
        self.assertEqual(ledger["per_bank"]["R"]["cold_loads"], 2)
        costlier = evaluate(calls[:2], {"W": path, "R": expensive_hold})
        self.assertEqual(costlier["per_bank"]["R"]["cold_loads"], 2)

    def test_return_clock_and_weighted_cost_with_two_shapes(self):
        path = ReturnPath(0., launch_efficiency=1., refill_efficiency=1., return_period_ticks=2)
        small = PumpRead("W", 0, 1.)
        calls = [MVMCall(0, 0, .5, (PumpRead("W", 0, 2.),)),
                 MVMCall(2, 4, .5, (small,)), MVMCall(3, 25, 1., (small,))]
        ledger = evaluate(calls, {"W": path})
        self.assertEqual((ledger["return_trips"], ledger["cold_loads"]), (1, 2))
        self.assertEqual(ledger["pump_wall_pj"], 3.)
        self.assertAlmostEqual(ledger["wall_fj_per_mac"], 1000*5/29.)

    def test_overlap_on_independent_banks_and_switching_back_to_old_version(self):
        path = ReturnPath(0., launch_efficiency=1., refill_efficiency=1.)
        ref = PumpRead("R", "fixed", 2.)
        calls = []
        for t, version in enumerate(("v0", "v1", "v0")):
            calls.append(MVMCall(t, 0, 0., (ref,)))
            calls.append(MVMCall(t, 9, 0., (PumpRead("W", version, 1.),)))
        ledger = evaluate(calls, {"R": path, "W": path})
        self.assertEqual(ledger["per_bank"]["R"]["cold_loads"], 1)
        self.assertEqual(ledger["per_bank"]["W"]["cold_loads"], 3)
        self.assertEqual(ledger["pump_wall_pj"], 5.)

    def test_reject_impossible_schedule_and_nonphysical_inputs(self):
        path = ReturnPath(0.)
        read = PumpRead("W", 0, 1.)
        call = MVMCall(0, 3, 0., (read,))
        for entries in ([], [call, call], [MVMCall(-1, 3, 0., (read,))],
                        [MVMCall(0, 3, float("nan"), (read,))]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                evaluate(entries, {"W": path})
        for args in ({"loss_db_per_trip": -1.}, {"loss_db_per_trip": 0., "refill_efficiency": 0.}):
            with self.assertRaises(ValueError):
                ReturnPath(**args)


if __name__ == "__main__":
    unittest.main()
