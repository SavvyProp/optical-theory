"""Exercise proposal feedback and delivery through the public architecture-loop CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("architecture_loop.py").resolve()
THREAD = "6b78f774-0b49-49ca-a73a-742b47c516d0"


class ArchitectureLoopTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="architecture-loop-test-")
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name)
        self.run_dir = self.scratch / "run with spaces"
        self.delivery_log = self.scratch / "queue.jsonl"
        self.queue_down = self.scratch / "queue-down"
        fake_cli = self.scratch / "codex"
        fake_cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "with open(os.environ['TEST_QUEUE_LOG'], 'a') as log:\n"
            "    print(json.dumps(sys.argv[1:]), file=log)\n"
            "if Path(os.environ['TEST_QUEUE_DOWN']).exists():\n"
            "    sys.exit('test queue unavailable')\n"
        )
        fake_cli.chmod(0o755)
        self.env = dict(
            os.environ,
            PATH=str(self.scratch) + os.pathsep + os.environ["PATH"],
            TEST_QUEUE_LOG=str(self.delivery_log),
            TEST_QUEUE_DOWN=str(self.queue_down),
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )

    def cli(self, command, *args, success=True):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), command, str(self.run_dir), *args],
            env=self.env, capture_output=True, text=True, timeout=30,
        )
        output = result.stdout + result.stderr
        if success:
            self.assertEqual(result.returncode, 0, output)
        else:
            self.assertNotEqual(result.returncode, 0, output)
        return output

    def proposal(self, filename, experiment):
        program = {
            "name": "Registered idler experiment " + experiment,
            "hypothesis": "Accumulating both quadratures can restore a signed output comb.",
            "construction": "Use one native-width programmable guide and coherent idler accumulation.",
            "falsifier": "Feed the complete first comb into a separately programmed second stage.",
            "experiment": experiment,
        }
        destination = self.scratch / filename
        destination.write_text(json.dumps(program))
        return destination

    def queued(self):
        return [json.loads(line) for line in self.delivery_log.read_text().splitlines()]

    def test_offline_research_rounds(self):
        self.cli("start", "--thread", THREAD, "--rounds", "2", "--widths", "4", "6", "--offline")
        first = self.run_dir / "round-001"
        second = self.run_dir / "round-002"
        self.assertTrue((first / "request.md").is_file())

        unknown = self.proposal("novel.json", "unimplemented-mirror-arm")
        self.cli("submit", "--round", "1", "--proposal", str(unknown))
        self.assertEqual(json.loads((first / "proposal.json").read_text()), json.loads(unknown.read_text()))
        self.assertEqual(json.loads((first / "result.json").read_text())["status"], "unmodeled")
        request = (second / "request.md").read_text()
        self.assertIn("unmodeled", request.lower())

        known = self.proposal("control.json", "hankel-full")
        self.cli("submit", "--round", "2", "--proposal", str(known))
        result = json.loads((second / "result.json").read_text())
        self.assertEqual(result["status"], "screened")
        self.assertEqual([check["width"] for check in result["widths"]], [4, 6])
        self.assertTrue(all(check["complex_field_pass"] for check in result["widths"]))
        self.assertTrue(result["swap"]["complex_field_pass"])
        self.assertFalse(result["passes_field_spectrum_and_gain"])
        self.assertTrue(all(check["native_gain"]["status"] == "unverified" for check in result["widths"]))
        self.assertIsNone(result["physical"]["energy_fj_per_mac"])
        self.cli("status")
        self.assertFalse((self.run_dir / "round-003").exists())
        self.assertFalse(self.delivery_log.exists())

    def test_circular_fold_odd_width_and_pump_budget(self):
        self.cli("start", "--offline", "--rounds", "2", "--widths", "7", "8", "--tooth-cap", "8")
        circular = self.proposal("circular.json", "circulant-full-optical-fold")
        ordinary = self.proposal("ordinary.json", "hankel-full")
        self.cli("submit", "--round", "1", "--proposal", str(circular))
        self.cli("submit", "--round", "2", "--proposal", str(ordinary))
        folded = json.loads((self.run_dir / "round-001" / "result.json").read_text())
        hankel = json.loads((self.run_dir / "round-002" / "result.json").read_text())

        odd, even = folded["widths"]
        self.assertEqual(odd["width"], 7)
        self.assertTrue(odd["complex_field_pass"])
        self.assertLess(odd["cascade_relative_error"], 1e-10)
        self.assertEqual((even["width"], even["pump_teeth"]), (8, 8))
        self.assertTrue(even["within_pump_budget"])
        full = hankel["widths"][1]
        self.assertEqual((full["width"], full["pump_teeth"]), (8, 15))
        self.assertFalse(full["within_pump_budget"])

    def test_loaded_gain_in_round_feedback(self):
        self.cli("start", "--offline", "--rounds", "2", "--widths", "8")
        file = self.proposal("active.json", "circulant-full-optical-fold")
        proposal = json.loads(file.read_text())
        budget = dict(experiment=proposal["experiment"], width=8, source="Synthetic loaded comb test",
                      preamp_gain_db=-6., available_gain_db=4., required_peak_output_mw=4.,
                      linear_output_limit_mw=6., restoration_wall_mw=1., rate_gvec_s=1.)
        proposal["gain_budgets"] = [budget]
        file.write_text(json.dumps(proposal))
        self.cli("submit", "--round", "1", "--proposal", str(file))
        first = json.loads((self.run_dir / "round-001" / "result.json").read_text())
        self.assertTrue(first["widths"][0]["complex_field_pass"])
        self.assertFalse(first["passes_field_spectrum_and_gain"])
        self.assertIn("insufficient_gain", (self.run_dir / "round-002" / "request.md").read_text())
        budget["available_gain_db"] = 8.
        file.write_text(json.dumps(proposal))
        self.cli("submit", "--round", "2", "--proposal", str(file))
        second = json.loads((self.run_dir / "round-002" / "result.json").read_text())
        self.assertTrue(second["passes_field_spectrum_and_gain"])
        self.assertFalse(second["passes_field_spectrum_gain_and_area"])
        self.assertEqual(second["widths"][0]["native_gain"]["gain_margin_db"], 2.)
        self.assertFalse(second["physical"]["optical_handoff_verified"])
        self.assertIsNone(second["physical"]["energy_fj_per_mac"])

    def test_matched_area_and_fixed_area_throughput(self):
        self.cli("start", "--offline", "--rounds", "4", "--widths", "8", "--area-budgets-mm2", "50", "100")
        file = self.proposal("floorplan.json", "circulant-full-optical-fold")
        proposal = json.loads(file.read_text())
        base = dict(experiment=proposal["experiment"], width=8, source="Synthetic complete optical layout")
        proposal["gain_budgets"] = [dict(**base, preamp_gain_db=-6., available_gain_db=8.,
            required_peak_output_mw=4., linear_output_limit_mw=6., restoration_wall_mw=1., rate_gvec_s=1.)]
        for index, (total, rate, bound, expected_copies, combined) in enumerate((
                (49., .5, False, [1, 2], False), (50., 1., False, [1, 2], True),
                (101., 1., False, [0, 0], True), (12., 1., True, [4, 8], False)), 1):
            if bound:
                area = dict(area_lower_bound_mm2=total)
            else:
                area = dict(footprint=dict(devices={"waveguides": {"all_sites_mm2": total-8.}},
                    passive_delays={"return": {"all_sites_mm2": 3.}}, device_sites_mm2=total-8.,
                    passive_delay_sites_mm2=3., access_routing_and_separation_mm2=5.,
                    photonic_allocation_including_bare_gain_dies_mm2=total))
            proposal["area_budgets"] = [dict(**base, rate_gvec_s=rate, **area)]
            file.write_text(json.dumps(proposal))
            self.cli("submit", "--round", str(index), "--proposal", str(file))
            result = json.loads((self.run_dir / f"round-{index:03d}" / "result.json").read_text())
            self.assertTrue(result["passes_field_spectrum_and_gain"])
            density = result["widths"][0]["optical_area"]["density"]
            self.assertEqual([p["copies"] for p in density["fixed_area"]], expected_copies)
            self.assertEqual(density["area_complete"], not bound)
            self.assertAlmostEqual(density["useful_tops_per_mm2"], 2*64*rate/1000/total)
            self.assertEqual(result["passes_field_spectrum_gain_and_area"], combined)
            for budget, copies in zip(result["largest_native_matrix_by_area"], expected_copies):
                winner = budget["site_floor_only" if bound else "complete_layout"]
                if copies:
                    self.assertEqual((winner["width"], winner["independent_coefficients"]), (8, 64))
                    self.assertEqual(winner["area_mm2"], total)
                    self.assertEqual(winner["loaded_gain_at_layout_rate"], rate == 1.)
                else:
                    self.assertIsNone(winner)

    def test_native_mode_port_and_registered_construction(self):
        self.cli("start", "--offline", "--rounds", "2", "--widths", "8", "16",
                 "--area-budgets-mm2", "25", "150")
        file = self.proposal("mode-ring.json", "spatial-wdm-dfg-ring")
        proposal = json.loads(file.read_text())
        proposal["native_ports"] = [dict(width=8, spatial_modes=2, teeth_per_mode=4),
                                    dict(width=16, spatial_modes=4, teeth_per_mode=4)]
        proposal["native_ports"][0]["teeth_per_mode"] = 3
        file.write_text(json.dumps(proposal))
        self.assertIn("teeth_per_mode", self.cli("submit", "--round", "1", "--proposal", str(file), success=False))
        proposal["native_ports"][0]["teeth_per_mode"] = 4
        file.write_text(json.dumps(proposal))
        self.cli("submit", "--round", "1", "--proposal", str(file))
        first = json.loads((self.run_dir / "round-001" / "result.json").read_text())
        self.assertEqual(first["area_budgets_mm2"], [25., 150.])
        self.assertTrue(all(row["complex_field_pass"] for row in first["widths"]))
        self.assertFalse(first["passes_field_spectrum_and_gain"])
        widest = first["largest_native_matrix_by_area"][-1]
        self.assertEqual(widest["site_floor_only"]["width"], 16)
        self.assertIsNone(widest["complete_layout"])
        proposal["experiment"] = "circulant-parallel-stored-fields"
        proposal["area_budgets"] = [dict(width=16, area_lower_bound_mm2=1., rate_gvec_s=1.,
                                          source="Unrelated footprint", experiment=proposal["experiment"])]
        file.write_text(json.dumps(proposal))
        self.cli("submit", "--round", "2", "--proposal", str(file))
        folder = self.run_dir / "round-002"
        second = json.loads((folder / "result.json").read_text())
        self.assertFalse((folder / "scaling.json").exists())
        self.assertEqual(second["status"], "unmodeled")
        self.assertIsNone(second["swap"])
        self.assertTrue(all(r["status"] == "unmodeled-port" for r in second["widths"]))
        self.assertTrue(all(p["site_floor_only"] is p["complete_layout"] is None
                            for p in second["largest_native_matrix_by_area"]))

    def test_stored_field_with_serial_hankel_reference(self):
        self.cli("start", "--offline", "--rounds", "1", "--widths", "5", "8",
                 "--tooth-cap", "8", "--seed", "261126", "--compare-repeated-hankel")
        proposal = self.proposal("stored.json", "circulant-stored-field-optical-fold")
        self.cli("submit", "--round", "1", "--proposal", str(proposal))
        result = json.loads((self.run_dir / "round-001" / "result.json").read_text())
        self.assertFalse(result["passes_field_spectrum_and_gain"])
        self.assertTrue(all(row["complex_field_pass"] for row in result["widths"]))
        sweep = result["physical"]["native_width_sweep"]
        self.assertEqual((sweep["eligible_count"], sweep["max_width"]), (7, 8))
        reference = result["repeated_hankel_baseline"]
        serial = reference["widths"][1]
        self.assertEqual((serial["guide_visits"], serial["pump_teeth"]), (6, 15))
        self.assertFalse(serial["within_pump_budget"])
        self.assertTrue(serial["proposal_on_same_factor_generated_targets"]["complex_field_pass"])
        self.assertTrue(reference["supplied_dense_test"]["complex_field_pass"])
        self.assertIn("1/1 rounds completed", self.cli("status"))

    def test_queue_retry_and_idempotent_submission(self):
        self.queue_down.touch()
        self.cli("start", "--thread", THREAD, "--rounds", "2", "--widths", "4", "6", success=False)
        self.assertTrue((self.run_dir / "round-001" / "request.md").is_file())
        self.queue_down.unlink()
        self.cli("notify")
        self.assertEqual(len(self.queued()), 2)

        proposal = self.proposal("proposal.json", "hankel-half")
        self.queue_down.touch()
        self.cli("submit", "--round", "1", "--proposal", str(proposal), success=False)
        recorded = (self.run_dir / "round-001" / "result.json").read_bytes()
        self.assertFalse(json.loads(recorded)["swap"]["complex_field_pass"])
        self.assertTrue((self.run_dir / "round-002" / "request.md").is_file())
        self.queue_down.unlink()
        self.cli("notify")
        deliveries = self.queued()
        self.assertEqual(len(deliveries), 4)
        for args in deliveries:
            self.assertEqual(args[0], "queue")
            self.assertEqual(args[args.index("--thread") + 1], THREAD)
            self.assertTrue(args[args.index("--message") + 1].strip())
            self.assertIn("--resume", args)

        self.cli("submit", "--round", "1", "--proposal", str(proposal))
        self.assertEqual((self.run_dir / "round-001" / "result.json").read_bytes(), recorded)
        self.assertEqual(self.queued(), deliveries)
        self.assertFalse((self.run_dir / "round-003").exists())

    def test_grouped_round_keeps_above_target_and_matches_the_workload(self):
        from grouped_circular import power_denominator
        self.cli("start", "--offline", "--rounds", "1", "--widths", "16", "32", "--tooth-cap", "64",
                 "--mlp-passes", "3", "--pump-return-trips", "2")
        proposal = self.proposal("grouped.json", "circulant-parallel-stored-fields")
        self.cli("submit", "--round", "1", "--proposal", str(proposal))
        folder = self.run_dir / "round-001"
        result = json.loads((folder / "result.json").read_text())
        self.assertTrue(all(r["complex_field_pass"] for r in result["widths"]))
        self.assertFalse(result["passes_field_spectrum_and_gain"])
        costs = json.loads((folder / "scaling.json").read_text())
        repeated = costs["repeated_mlp_energy"]
        self.assertEqual(repeated["assumptions"]["model_passes"], 3)
        self.assertEqual(repeated["assumptions"]["complete_return_trips_between_reads"], 2)
        family = repeated["widths"][1]["families"]["grouped_sfg"]
        frozen, fast = family["frozen_mlp"], family["adaptive_forward"]
        self.assertEqual((frozen["cold_loads"], frozen["reuse_reads"], frozen["return_trips"]), (2, 4, 8))
        self.assertEqual(frozen["useful_macs"], 6*32**2)
        self.assertLess(frozen["wall_fj_per_mac"], family["fresh_fj_mac"])
        self.assertEqual(fast["reuse_reads"], 0)
        self.assertAlmostEqual(fast["wall_fj_per_mac"], family["fresh_fj_mac"])
        ref = repeated["widths"][1]["families"]["serial_fwm_balanced"]["adaptive_forward"]["example_bank"]
        self.assertEqual((ref["weights"]["reuse_reads"], ref["reference"]["reuse_reads"]), (0, 2))
        small, large = costs["widths"]
        self.assertEqual(small["energy_optimal_sfg_branches"], 1)
        self.assertGreater(large["energy_optimal_sfg_branches"], 1)
        self.assertGreater(large["sfg_grouped"]["4"]["electrical_fj_mac"], 10)
        self.assertLess(large["sfg_grouped"]["4"]["electrical_fj_mac"],
                        large["sfg_stored"]["4"]["electrical_fj_mac"])
        ratio = costs["doubling"][0]["families"]["sfg_grouped"]
        self.assertAlmostEqual(ratio["vector_energy_ratio"], 4*ratio["fj_mac_ratio"])
        self.assertAlmostEqual(power_denominator(19, 1)/19**2, power_denominator(57, 3)/57**2)

        self.run_dir = self.scratch / "continued"
        self.cli("start", "--offline", "--rounds", "1", "--prior-round", str(folder))
        request = (self.run_dir / "round-001" / "request.md").read_text()
        self.assertIn("10 fJ per useful real MAC is a viability reference", request)
        self.assertIn("Registered idler experiment circulant-parallel-stored-fields", request)


if __name__ == "__main__":
    unittest.main()
