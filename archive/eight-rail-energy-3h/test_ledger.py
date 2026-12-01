"""Independent scalar recovery of all electrical terms in a small synthetic trace."""
import unittest
import json
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

from ledger import Pricing, opa_meter, price_stage
from sensitivity import build


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.raw = dict(
            macs=1000, issue_ns=6., stage=1, weight_source_optical_pj=[120., 12., 18.],
            weight_direct_optical_pj=30.,
            row=dict(cold_source_optical_pj=40., hot_source_optical_pj=4.),
            input=dict(cold_source_optical_pj=20., hot_source_optical_pj=2.),
            rf_line_pj=13., rf_driver_channels=3, native_signal_optical_pj=5.,
        )
        self.p = Pricing(pump_source_efficiency=.25, pump_delivery_db=0., rf_efficiency=.65)

    def test_recovery_at_distinct_residences(self):
        # Hand arithmetic with 1000 useful MACs makes pJ/vector = fJ/MAC here.
        out = price_stage(self.raw, 4, 10, self.p)
        self.assertAlmostEqual(out["parts_fj_mac"]["matrix_weight_pump"], (120 + 3*15)/4/.25)
        self.assertAlmostEqual(out["parts_fj_mac"]["row_pump"], (40 + 9*4)/10/.25)
        self.assertAlmostEqual(out["parts_fj_mac"]["input_pump"], (20 + 9*2)/10/.25)

        self.assertAlmostEqual(out["parts_fj_mac"]["rf_switches"], 13/.65)
        self.assertAlmostEqual(out["total_fj_mac"], 230.6)
        self.assertAlmostEqual(out["legacy_launch_boundary_fj_mac"], out["total_fj_mac"])
        self.assertAlmostEqual(out["first_fj_mac"], (120+40+20)/.25+13/.65)
        self.assertAlmostEqual(out["fresh_matrix_fj_mac"], (120+7.6+3.8)/.25+13/.65)
        self.assertAlmostEqual(out["fresh_direct_fj_mac"], (30+7.6+3.8)/.25+13/.65)
        self.assertAlmostEqual(out["hot_fj_mac"], (15+4+2)/.25+13/.65)
        self.assertAlmostEqual(price_stage(self.raw, None, None, self.p)["total_fj_mac"], out["hot_fj_mac"])

    def test_reprice_special_array_keeps_both_firings_and_local_residence(self):
        from pricing_bridge import reprice_document
        here=Path(__file__).resolve().parent/"return-study"
        cases=(("dual-filter25-dump.json",2,2,128),("temporal-return-complete.json",2,1,128),
               ("single-parity/balanced-A-screen.json",1,1,64))
        for filename,firings,circuits,sites in cases:
            raw=json.loads((here/filename).read_text())
            checked=reprice_document(raw)
            self.assertEqual(checked,reprice_document(checked))
            first=checked["stages"][0]
            self.assertAlmostEqual(first["fj_mac"],raw["stages"][0]["fj_mac"])
            meter=first["batch_meter" if firings==2 else "raw_meter"]
            self.assertEqual(meter["rf_driver_channels"],circuits*checked["rf_driver"]["rf_driver_channels"])
            self.assertAlmostEqual(meter["rf_line_pj"],firings*checked["rf_driver"]["rf_line_pj"])
            self.assertEqual(meter["macs"],firings*1024**2)
            self.assertEqual(first["ledger"]["weights_reads"]*firings,96)
            panel=build(checked)
            self.assertEqual(panel["useful_real_macs_per_vector"],1024**2)
            self.assertEqual(panel["cases"]["same_96_all_reset"]["read_horizon"]["weights"],96//firings)
            self.assertAlmostEqual(panel["cases"]["nominal"]["stage_fj_mac"][0],first["fj_mac"])
            override=replace(Pricing(**first["ledger"]["pricing"]),rf_efficiency=.5)
            revised=reprice_document(checked,override)["stages"][0]["ledger"]
            self.assertAlmostEqual(revised["parts_fj_mac"]["rf_switches"],meter["rf_line_pj"]/.5*1000/meter["macs"])
            if sites==64:
                self.assertEqual(checked["rf_driver"]["actuated_matrix_guides"],64)

    def test_balanced_pair_preserves_both_local_drivers(self):
        from pricing_bridge import reprice_document
        here=Path(__file__).resolve().parent/"return-study"
        small=json.loads((here/"single-parity/balanced-A-screen.json").read_text())
        pair=json.loads((here/"single-parity/paired-control.json").read_text())
        priced=reprice_document(pair)
        meter=priced["stages"][0]["batch_meter"]
        self.assertEqual(meter["rf_driver_channels"],2*small["rf_driver"]["rf_driver_channels"])
        self.assertEqual(meter["rf_line_pj"],2*small["rf_driver"]["rf_line_pj"])
        drive=small["stages"][0]["ledger"]["parts_fj_mac"]["rf_switches"]
        self.assertAlmostEqual(priced["stages"][0]["ledger"]["parts_fj_mac"]["rf_switches"],drive)
        self.assertEqual(priced,reprice_document(priced))

    def test_separate_electrodes_and_recorded_release_width(self):
        from rf_schedule import GEOMETRY_SCHEMA, SCHEMA, reprice_raw_meter, separate_return_drive

        ref = Path(__file__).with_name("qualification") / "current.json"
        stage = json.loads(ref.read_text())
        common = stage.get("rf_driver_legacy_common_return", stage["rf_driver"])
        raw = stage["stages"][0]["raw_meter"]
        drive = separate_return_drive(common, 4.5, 2)
        local, guard, shutter = [p["wall_pj"] for p in common["waveforms"]]
        release = drive["partial_release_waveforms"][0]["wall_pj"]
        expected = 64*(2*local + guard + release) + 4*(guard + shutter)
        self.assertAlmostEqual(drive["rf_line_pj"], expected*.65)
        self.assertAlmostEqual(drive["partial_release_window_ps"], 62.5 + common["edge_ps"])
        self.assertEqual(drive["switched_electrode_windows_per_vector"], 528)
        self.assertEqual(drive["rf_driver_channels"], 136)
        self.assertGreater(release, local)
        for tag, field in ((None,"common_return_line_pj"), (GEOMETRY_SCHEMA,"geometry_two_short_line_pj"),
                           (SCHEMA,"rf_line_pj")):
            saved = dict(raw, rf_line_pj=drive[field])
            if tag is None:
                saved.pop("rf_pulse_schedule", None)
            else:
                saved["rf_pulse_schedule"] = tag
            corrected = reprice_raw_meter(saved, common, 4.5, 2)
            self.assertAlmostEqual(corrected["rf_line_pj"], expected*.65)
            self.assertEqual(corrected, reprice_raw_meter(corrected, drive, 4.5, 2))

    def test_delivery_affects_external_injection_once(self):
        p = replace(self.p, pump_delivery_db=3.01029995664, weight_preparation_efficiency=.50)
        a = price_stage(self.raw, 4, 10, self.p)["parts_fj_mac"]
        b = price_stage(self.raw, 4, 10, p)["parts_fj_mac"]
        self.assertAlmostEqual(b["matrix_weight_pump"], 4*a["matrix_weight_pump"])
        self.assertAlmostEqual(b["row_pump"], 2*a["row_pump"])
        self.assertEqual(a["rf_switches"], b["rf_switches"])

    def test_default_supplied_pumps_and_archived_price(self):
        on_chip=price_stage(self.raw,4,10)
        self.assertEqual(on_chip["pump_boundary"],"on_chip")
        self.assertAlmostEqual(on_chip["parts_fj_mac"]["matrix_weight_pump"],(120+3*15)/4)
        self.assertAlmostEqual(on_chip["total_fj_mac"],(120+3*15)/4+7.6+3.8+13/.65)
        copied={"pricing":dict(pump_delivery_db=.7,pump_source_efficiency=.25,control_mw=2,
                               weight_preparation_efficiency=.5)}
        restored=Pricing.for_config(copied)
        self.assertEqual(restored,replace(Pricing(),control_mw=2))
        charged=Pricing.for_config(dict(copied,pump_boundary="electrical"))
        self.assertEqual(charged.pump_source_efficiency,.25)
        self.assertEqual(charged.pump_delivery_db,.7)
        self.assertEqual(charged.on_chip_pumps(),restored)
        self.assertEqual(Pricing.for_config({"pump_boundary":"electrical"}),
                         replace(Pricing(),pump_source_efficiency=.10,pump_delivery_db=1.5))
        with self.assertRaises(ValueError):
            Pricing.for_config({"pump_boundary":"other"})

    def test_routed_lap_replaces_original_electrode_and_times_fourth_port(self):
        from native_route import ROUTES, return_loss_budget
        physical = ROUTES["hybrid_spiral_and_two_transitions"]
        first = return_loss_budget(4.5,.75,prior_extra_native_db=.01,**physical)
        replaced = return_loss_budget(4.5,.75,prior_extra_native_db=.01,
                         **dict(physical,frame_selector_mm=0.,frame_selector_total_db=0.))
        assert "fast_electrode" not in first["parts_db_per_lap"]["signal"]
        for arm in ("signal","partial"):
            total = first["configured_native_return_db_excluding_guide"][arm]
            cfg = first["replay_overrides"]
            self.assertAlmostEqual(total,.189+cfg["extra_native_return_db"]+cfg["extra_"+arm+"_return_db"])
        self.assertAlmostEqual(replaced["native_spool_mm"]["partial"]-first["native_spool_mm"]["partial"],4.)
        self.assertAlmostEqual(first["replacement_native_route_db"]["signal"],replaced["replacement_native_route_db"]["signal"])
        self.assertAlmostEqual(first["replacement_native_route_db"]["partial"]-replaced["replacement_native_route_db"]["partial"],.15-.4*.024)

    def test_native_carrier_only_on_first_stage(self):
        p = replace(self.p, charge_native_source=True, native_delivery_db=0., native_source_efficiency=.25)
        self.assertEqual(price_stage(self.raw, pricing=p)["parts_fj_mac"]["native_input"], 20.)
        self.assertEqual(price_stage(dict(self.raw, stage=2), pricing=p)["parts_fj_mac"]["native_input"], 0.)

    def test_fixed_power_additive_or_all_in(self):
        p = replace(self.p, control_mw=2., rf_idle_mw_per_channel=1., utilization=.5)
        parts = price_stage(self.raw, pricing=p)["parts_fj_mac"]
        self.assertEqual(parts["fixed_bias_and_control"], (2.+3)*6/.5)
        self.assertEqual(parts["rf_switches"], 20.)
        p = replace(p, rf_idle_mw_per_channel=0., rf_all_in_mw_per_channel=4.)
        parts = price_stage(self.raw, pricing=p)["parts_fj_mac"]
        self.assertEqual(parts["rf_switches"], 3*4*6/.5)
        self.assertEqual(parts["fixed_bias_and_control"], 2.*6/.5)
        with self.assertRaises(ValueError):
            replace(p, rf_idle_mw_per_channel=1.)

    def test_absent_input_and_invalid_meter(self):
        self.assertIsNone(opa_meter(None))
        inactive = price_stage(dict(self.raw, input=None), pricing=self.p)
        self.assertEqual(inactive["parts_fj_mac"]["input_pump"], 0.)
        with self.assertRaises(ValueError):
            price_stage(dict(self.raw, weight_source_optical_pj=[120.]), pricing=self.p)
        with self.assertRaises(ValueError):
            price_stage(self.raw, 0, 2048, self.p)
        with self.assertRaises(ValueError):
            replace(self.p, pump_source_efficiency=1.2)

    def test_pump_coupler_units(self):
        cell = SimpleNamespace(m=8, winenergy=1.125, slope_opa=1.5,
                               o=SimpleNamespace(coupling=.5), r=2., feed=.1)
        optical = opa_meter(cell)
        self.assertEqual(optical["cold_source_optical_pj"], 32.)
        self.assertAlmostEqual(optical["hot_source_optical_pj"], .08)

    def test_material_sensitivity_holds_optical_replay_fixed(self):
        # Leave physical channel count out of this synthetic early-style record.
        raw = dict(self.raw)
        del raw["rf_driver_channels"]
        example = dict(status="ok", settings=dict(rf_group=2, length_mm=.75, return_db=3.3,
                       amplifier_return_db=None, reads=96, amplifier_reads=2048),
                       stages=[dict(raw_meter=raw), dict(raw_meter=dict(raw,stage=2))])
        case = build(example)["cases"]
        standard = case["nominal"]["mean_parts_fj_mac"]
        separate = case["separate_sources"]["mean_parts_fj_mac"]
        self.assertAlmostEqual(separate["matrix_weight_pump"], 2*standard["matrix_weight_pump"])
        self.assertAlmostEqual(separate["row_pump"], .4*standard["row_pump"])
        self.assertAlmostEqual(case["rf_idle_10mw"]["change_from_nominal_fj_mac"], 136*10*6.)
        self.assertAlmostEqual(case["rf_idle_10mw_ten_pct_duty"]["change_from_nominal_fj_mac"], 136*10*6./.1)
        self.assertAlmostEqual(case["rf_all_in_336mw"]["mean_parts_fj_mac"]["rf_switches"], 136*336*6.)
        self.assertEqual(case["ten_pct_duty"]["change_from_nominal_fj_mac"], 0.)
        self.assertGreater(case["standalone_x"]["stage_fj_mac"][0], case["nominal"]["stage_fj_mac"][0])
        self.assertEqual(case["standalone_x"]["stage_fj_mac"][1], case["nominal"]["stage_fj_mac"][1])
        self.assertLess(case["fully_warm"]["mean_stage_fj_mac"], case["nominal"]["mean_stage_fj_mac"])
        for stage in example["stages"]:
            stage["ledger"]=dict(pricing={"pump_delivery_db":.7})
        example["settings"]["reads"]=48
        premium=build(example,{"pump_source_efficiency":.25})["cases"]
        self.assertEqual(premium["custom"]["pricing"]["pump_delivery_db"],.7)
        self.assertEqual(premium["source_25pct"]["read_horizon"]["weights"],48)
        self.assertAlmostEqual(premium["source_25pct"]["mean_stage_fj_mac"],
                               premium["custom"]["mean_stage_fj_mac"])
        self.assertGreater(case["one_read_all_cold"]["mean_stage_fj_mac"], case["nominal"]["mean_stage_fj_mac"])


if __name__ == "__main__":
    unittest.main()
