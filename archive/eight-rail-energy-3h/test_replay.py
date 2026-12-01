"""Small deterministic physical tests for the production DFG energy replay."""
import math
from types import SimpleNamespace
import unittest

import numpy as np

import replay


def scalar_interaction(signal, partial, pump):
    waves = [np.array([z], dtype=complex) for z in (signal,partial,pump)]
    replay.bank.propagate(1,*waves,18)
    return [float(np.abs(z[0])**2) for z in waves]


class ReplayPhysics(unittest.TestCase):
    def test_campaign_prices_copied_package_proposals_at_one_boundary(self):
        import json
        from importlib.util import module_from_spec, spec_from_file_location
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from ledger import Pricing
        spec=spec_from_file_location("eight_rail_campaign",Path(__file__).with_name("campaign.py"))
        campaign=module_from_spec(spec)
        spec.loader.exec_module(campaign)
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"proposals").mkdir()
            cfg=dict(material_card="reference_low_loss",return_db=1.7,amplifier_return_db=1.7,
                     pricing={"pump_delivery_db":.7,"control_mw":2})
            (folder/"proposals"/"one.json").write_text(json.dumps({"candidates":[{"config":cfg}]}))
            for boundary in ("on_chip","electrical"):
                p=campaign.Proposer(folder,["reference_low_loss"],{"reference_low_loss":.75},pump_boundary=boundary)
                phase,trial=p.propose(0.)
                self.assertEqual(phase,"semantic")
                self.assertEqual(trial["pump_boundary"],boundary)
                self.assertEqual(trial["return_db"],1.7)
                selected=Pricing.for_config(trial)
                self.assertEqual(selected.control_mw,2.)
                self.assertEqual(selected.pump_delivery_db,0. if boundary=="on_chip" else .7)

    def test_single_parity_keeps_rail_sites_and_removes_only_unused_local_guides(self):
        import json
        from importlib.util import module_from_spec, spec_from_file_location
        from pathlib import Path
        from rf_schedule import grouped_deskew
        base=Path(__file__).resolve().parent
        spec=spec_from_file_location("current_eight_rail_area",base/"area.py")
        area=module_from_spec(spec)
        spec.loader.exec_module(area)
        path=base/"return-study/single-parity/reference-plus3.json"
        raw=json.loads(path.read_text())
        result=area.area_for_record(raw)
        counts=result["counts"]
        self.assertEqual((counts["matrix_DFG_SFG_guides"],counts["native_loops"],counts["output_sum_2_to_1"]),(64,128,56))
        self.assertEqual((counts["additional_input_opa_guides"],counts["terminal_OPA_guides"],counts["terminal_shutters"]),(8,8,8))
        self.assertEqual((counts["total_edge_ports_including_odd_terminations"],counts["rf_terminations"]),(248,72))
        self.assertAlmostEqual(result["rf_deskew"]["area_mm2"],106.71962106446908)
        balanced=area.area_for_record(dict(raw,balanced_parity=True))
        self.assertEqual(balanced["counts"]["total_edge_ports_including_odd_terminations"],240)
        self.assertEqual((balanced["counts"]["input_fanout_trees"],balanced["counts"]["fanout_leaves_per_tree"]),(16,4))
        self.assertAlmostEqual(result["cases"]["packed"]["occupied_mm2"]-balanced["cases"]["packed"]["occupied_mm2"],
                               8*.60/7+8*.0381)
        pair=dict(raw,balanced_parity=True,two_vectors_per_issue=True,number_of_matrix_guides=128,
                  rate_TOPS=2*raw["rate_TOPS"],stages=[dict(lane_meters=[s["raw_meter"]]*2) for s in raw["stages"]])
        for independent,links,banks,lands in ((True,0,128,480),(False,64,64,352)):
            dual=area.area_for_record(dict(pair,pair=dict(independent_returns=independent),external_weight_banks=banks))
            self.assertEqual(dual["counts"]["total_edge_ports_including_odd_terminations"],lands)
            self.assertEqual((dual["counts"]["offchip_matrix_weight_banks"],dual["counts"]["high_band_interlane_links"]),(banks,links))
            self.assertEqual((dual["counts"]["input_fanout_trees"],dual["counts"]["fanout_leaves_per_tree"]),(32,4))
            self.assertAlmostEqual(dual["cases"]["packed"]["occupied_mm2"],
                                   2*balanced["cases"]["packed"]["occupied_mm2"]+links*(2.5*.11-2*.0381))
        routed=area.area_for_record(dict(pair,pair=dict(register_static_path=True,additional_native_dump_allowance_mm2_per_site=.0275),
                                        external_weight_banks=64,matrix_calibration=dict(sustained_rate_TOPS=245.)))
        self.assertEqual((routed["counts"]["installed_interlane_phase_trims"],routed["counts"]["extra_interlane_native_dumps"]),(64,64))
        self.assertAlmostEqual(routed["cases"]["packed"]["occupied_mm2"]-dual["cases"]["packed"]["occupied_mm2"],64*(.06+.0275))
        self.assertAlmostEqual(routed["cases"]["packed"]["sustained_TOPS_per_mm2"],245/routed["cases"]["packed"]["occupied_mm2"])
        dual=raw["reference_two_parity_rf"]
        for k,v in grouped_deskew(128,4.5,2).items(): self.assertAlmostEqual(dual[k],v)

    def test_passive_spool_residual_phase_is_separate_from_calibrated_curvature(self):
        from dataclasses import replace
        from passive_dispersion import dispersion_budget
        c=replay.Settings(length_mm=.75,rf_mm=4.5,error_through_release=True,
                          passive_signal_beta2_ps2_km=10.,passive_partial_beta2_ps2_km=-50.)
        known=dispersion_budget(c)
        actual=dispersion_budget(replace(c,calibrated_passive_signal_beta2_ps2_km=0.,
                                          calibrated_passive_partial_beta2_ps2_km=0.))
        for arm, beta in (("signal",10.),("partial",-50.)):
            gdd=beta*actual[arm]["spool_mm"]*1e-6
            edge=.5*(2*np.pi*1.572)**2*66*gdd
            self.assertAlmostEqual(actual[arm]["unknown_edge_phase_after_66_laps_rad"],edge)
            self.assertAlmostEqual(known[arm]["physical_gdd_ps2_per_spool"],gdd)
            self.assertEqual(known[arm]["unknown_gdd_ps2_per_spool"],0.)
        self.assertIsNone(dispersion_budget(replay.Settings()))

    def test_named_native_routes_track_changed_geometry_and_preserve_extra_gdd_cost(self):
        from dataclasses import replace
        cfg = replay.Settings(native_route_scenario="monolithic_place_spiral",length_mm=.69,rf_mm=4.5,
                              error_through_release=True,extra_native_return_db=.01,extra_partial_return_db=.02)
        full = cfg.route_budget["configured_native_return_db_excluding_guide"]
        self.assertAlmostEqual(full["signal"],.2878371522762396)
        self.assertAlmostEqual(full["partial"],.30785843898181817)
        other = replace(cfg,length_mm=1.2,rf_mm=5.)
        self.assertLess(other.route_budget["parts_db_per_lap"]["signal"]["passive_spool"],
                        cfg.route_budget["parts_db_per_lap"]["signal"]["passive_spool"])
        original=replace(cfg,error_through_release=False)
        self.assertAlmostEqual(replay.flight_margins(cfg)["partial_margin_equivalent_mm"]-
                               replay.flight_margins(original)["partial_margin_equivalent_mm"],4.)
        self.assertIsNone(replace(cfg,native_route_scenario=None).route_budget)
        with self.assertRaises(ValueError):
            replace(cfg,native_route_scenario="unrecognized")

    def test_material_transit_fits_native_schedule(self):
        result=replay.flight_margins(replay.Settings(length_mm=1.5))
        self.assertGreater(result["partial_margin_equivalent_mm"],13)
        self.assertAlmostEqual(result["input_lap_ps"]-result["partial_lap_ps"],1000/(24*132))
        with self.assertRaises(ValueError):
            replay.flight_margins(replay.Settings(length_mm=20,rf_mm=5))

    def test_sfg_dfg_calibration_and_manley_rowe(self):
        for length in (.35,.75,1.5):
            cfg = replay.Settings(length_mm=length)
            term = replay.strength(replay.material(cfg),24.)
            t_ps=1000/24
            low_pj, other_pj, high_pj = .0002,.0003,.0005
            # One high photon carries the energy of two native photons. Fields
            # are normalized to 2*S*E for each low mode and S*E for the high.
            sig=math.sqrt(2*term*low_pj)
            part=math.sqrt(2*term*other_pj)
            high=math.sqrt(term*high_pj)
            sa,ia,pa=scalar_interaction(sig,part,0)
            sfg=pa/term
            expect=cfg.eta_sfg*(length/10)**2*low_pj*other_pj/t_ps
            self.assertAlmostEqual(sfg/expect,1,places=6)
            sb,ib,pb=scalar_interaction(sig,0,high)
            dfg=ib/(2*term)
            expect=.25*cfg.eta_sfg*(length/10)**2*low_pj*high_pj/t_ps
            self.assertAlmostEqual(dfg/expect,1,places=6)
            for before,after in [((sig**2,part**2,0),(sa,ia,pa)),
                                 ((sig**2,0,high**2),(sb,ib,pb))]:
                for mode in (0,1):
                    self.assertAlmostEqual(before[mode]+before[2],after[mode]+after[2],places=15)

    def test_two_quadratures_and_energy_conservation_at_finite_conversion(self):
        fields=[.25+.13j,.11-.09j,.4-.23j]
        final=scalar_interaction(*fields)
        initial=np.abs(fields)**2
        self.assertLess(abs(initial.sum()+initial[2]-sum(final)-final[2]),3e-9)

    def small_guide(self, length, slices, integrator, losses=(0,0,0), beta=(0,0,0)):
        cfg=replay.Settings(length_mm=length,guide_slices=slices,integrator=integrator,
                            signal_loss_db_cm=losses[0],partial_loss_db_cm=losses[1],
                            pump_loss_db_cm=losses[2],beta2_signal_ps2_km=beta[0],
                            beta2_idler_ps2_km=beta[1],beta2_high_ps2_km=beta[2])
        fs=528
        fr=np.fft.fftfreq(fs)*fs
        mid=65.5
        omega=(fr-mid)*.024*2*np.pi
        phigh=(fr-2*mid)*.024*2*np.pi
        gdd=np.array(beta)*length/1e6
        q=tuple(.5*g*o**2 for g,o in zip(gdd,(omega,omega,phigh)))
        tw,iw=replay.tile.bus_loaded.walks(replay.material(cfg))
        w,linear=replay.guide_steps(cfg,omega,phigh,iw,tw,q)
        return SimpleNamespace(f=132,FS=fs,weights=w,linear_steps=linear,guide_gdd=gdd,
                               c=dict(pitch=24,walk_ps=tw,idler_walk_ps=iw,rk_substeps=3))

    def test_cold_paths_charge_separate_native_losses_once(self):
        op=self.small_guide(.75,3,"midpoint",losses=(26,20,2))
        for index,loss in enumerate([26,20,2]):
            values=[np.zeros(op.FS,dtype=complex) for _ in range(3)]
            values[index][0]=1.
            replay.MatrixCore.one_mix(op,*values)
            measured=np.vdot(values[index],values[index]).real
            self.assertAlmostEqual(measured,10**(-loss*.075/10),places=11)

    @staticmethod
    def pair_error(op,j,k):
        t=np.arange(op.FS)/op.FS
        e=1e-4
        s=e*np.exp(2j*np.pi*j*t)
        p=e*np.exp(2j*np.pi*(j+k)*t)
        i=np.zeros(op.FS,dtype=complex)
        replay.MatrixCore.one_mix(op,s,i,p)
        actual=np.mean(i*np.exp(-2j*np.pi*k*t))/e**2
        qi=.5*op.guide_gdd[1]*(2*np.pi*(k-65.5)*.024)**2
        analytic=replay.pair_transfer(op,j,k)*np.exp(-1j*qi)
        return abs(actual-analytic)

    def test_finite_band_pair_and_convergence(self):
        for beta in [(0,0,0),(-190.42,-520.96,205.17)]:
            for j,k in [(65,66),(0,131),(131,131),(7,15)]:
                gauss=self.small_guide(.75,6,"gauss",beta=beta)
                self.assertLess(self.pair_error(gauss,j,k),2e-7)
            m3=self.small_guide(.75,3,"midpoint",beta=beta)
            m12=self.small_guide(.75,12,"midpoint",beta=beta)
            self.assertLess(self.pair_error(m12,0,0),self.pair_error(m3,0,0)/14)

    def test_chirped_grating_off_diagonal(self):
        for sweep in (-22.,22.):
            length=1.7
            op=self.small_guide(length,16,"gauss",beta=(-190.42,-520.96,205.17))
            z=(np.polynomial.legendre.leggauss(16)[0]+1)/2
            op.grating_sweep_phase=length*sweep
            phase=np.exp(-1j*replay.grating_phase(z,0.,op.grating_sweep_phase))
            op.qpm_phases=(phase,phase)
            op._training=False
            for j,k in ((0,0),(65,66),(131,10),(120,131)):
                self.assertLess(self.pair_error(op,j,k),1e-7)

    def test_residual_poling_phase_and_freely_returned_pump(self):
        for mismatch in (-.7,.7):
            length=.75
            k=6
            op=self.small_guide(length,k,"gauss")
            op.program_qpm_phase=mismatch*length
            nodes=(np.polynomial.legendre.leggauss(k)[0]+1)/2
            phase=np.exp(-1j*op.program_qpm_phase*nodes)
            op.qpm_phases=(phase,np.ones_like(phase))
            op._training=False
            for j,i in [(66,65),(131,120),(0,0)]:
                self.assertLess(self.pair_error(op,j,i),2e-7)
            t=np.arange(op.FS)/op.FS
            a=1e-4
            signal=a*np.exp(2j*np.pi*65*t)
            partial=a*np.exp(2j*np.pi*66*t)
            written=np.zeros(op.FS,dtype=complex)
            replay.MatrixCore.one_mix(op,signal,partial,written)
            sfg=np.mean(written*np.exp(-2j*np.pi*131*t))/a**2
            self.assertLess(abs(sfg+replay.pair_transfer(op,65,66).conjugate()),2e-7)
            pump=np.exp(2j*np.pi*131*t)
            original=pump.copy()
            replay.MatrixCore.one_mix(op,np.zeros_like(pump),np.zeros_like(pump),pump)
            self.assertLess(np.max(abs(pump-original)),2e-12)
            # Training a zero-detuning prediction must leave the actual
            # grating offset present on the optical runtime path only.
            op._training=True
            op.program_qpm_phase=0.
            self.assertLess(self.pair_error(op,66,65),2e-7)

    def test_physical_ingress_has_unit_vacuum(self):
        # A coherent vacuum at the input of a passive interleaver and fanout
        # must give one half-photon per output mode, with no shared excess.
        # Collapse many independent batches to verify the off-diagonal terms.
        op=SimpleNamespace(FS=16,ns=48,bright=10000,L=2,g=2,h=3,sites=18,span_delay=.48,
                           u=np.arange(48)/16-1,uclock=-.1,port=.88,norm=1.,
                           mix=np.broadcast_to(np.eye(2),(3,2,2)),
                           c=dict(carry_native_tails=True,edge_ps=1.5,pitch=24.),
                           branch_rng=np.random.default_rng(6041),_training=False)
        rng=np.random.default_rng(7123)
        strength=op.FS/(2*op.bright)
        cov=np.zeros((18,18),complex)
        n=0
        for _ in range(25):
            feed=replay.half_vacuum(rng,(32,3,48),op.FS,op.bright)
            y=replay.MatrixCore.ingress(op,feed).transpose(0,2,1).reshape(-1,18)
            cov+=y.T@y.conj()
            n+=len(y)
        self.assertLess(np.max(abs(cov/(n*strength)-np.eye(18))),.025)


if __name__=="__main__":
    unittest.main()
