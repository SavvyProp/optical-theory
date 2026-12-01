"""Two-stage, eight-rail DFG optical replay with material-specific attenuation and energy meters."""
import argparse
from dataclasses import asdict, dataclass, fields, replace
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / "2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation"
sys.path.insert(0, str(TRAINING))
import type_ii_read as tile
import banked_star as bank
from aperture import strength
from bus_material import ModalCoupon
from packet import HPJ
from restorer import UnfilteredPump
from wrappers import rotation
from native_route import ROUTES, native_flight, scenario_budget
from passive_dispersion import dispersion_budget


@dataclass(frozen=True)
class Settings:
    material_card: str | None = None
    length_mm: float = .75
    eta_sfg: float = 5.6
    ng_signal: float = 2.437
    ng_partial: float = 2.281
    ng_pump: float = 2.447
    beta2_signal_ps2_km: float = 0.
    beta2_idler_ps2_km: float = 0.
    beta2_high_ps2_km: float = 0.
    native_loss_db_cm: float = .5
    signal_loss_db_cm: float | None = None
    partial_loss_db_cm: float | None = None
    pump_loss_db_cm: float = 1.
    input_db: float = 0.
    input_mm: float = .85
    rf_mm: float = 3.
    rf_group: int = 2
    row_mm: float = 5.
    row_db: float = 45.
    brightness: int = 360000
    mask_db: float = .36
    reads: int = 96
    seed: int = 704993
    calls: int = 3
    challenge: str = "dense"
    return_db: float = 1.08
    feedback: float = .84
    amplifier_return_db: float | None = None
    amplifier_feedback: float = .5662897437165507
    amplifier_reads: int = 2048
    native_route_scenario: str | None = None
    error_through_release: bool = False
    extra_native_return_db: float = 0.
    extra_signal_return_db: float = 0.
    extra_partial_return_db: float = 0.
    guide_slices: int = 3
    integrator: str = "midpoint"
    native_gdd_compensation: float = 0.
    passive_signal_beta2_ps2_km: float = 0.
    passive_partial_beta2_ps2_km: float = 0.
    calibrated_passive_signal_beta2_ps2_km: float | None = None
    calibrated_passive_partial_beta2_ps2_km: float | None = None
    phase_mismatch_rad_mm: float = 0.
    calibrated_phase_mismatch_rad_mm: float | None = None
    qpm_end_to_end_sweep_rad_mm: float = 0.
    fresh: bool = False

    def __post_init__(self):
        if min(self.length_mm, self.eta_sfg, self.brightness, self.rf_mm, self.row_mm,
               self.input_mm, self.calls, self.reads, self.amplifier_reads, self.guide_slices) <= 0:
            raise ValueError("All optical dimensions, efficiencies, and sample counts must be positive.")
        if min(self.signal_loss, self.partial_loss, self.pump_loss_db_cm, self.return_db,
               self.opa_return, self.input_db) < 0:
            raise ValueError("Passive paths require nonnegative loss, front amplifier requires nonnegative gain.")
        if self.native_route_scenario is not None and self.native_route_scenario not in ROUTES:
            raise ValueError(f"Unknown physical native-route scenario {self.native_route_scenario!r}.")
        if not isinstance(self.error_through_release,bool):
            raise ValueError("error_through_release must be true or false.")
        if self.challenge not in ("dense", "focus"):
            raise ValueError("Input challenge must be dense or focus.")
        if self.integrator not in ("midpoint","gauss"):
            raise ValueError("Choose midpoint or gauss mixing quadrature.")
        if not 0 <= self.native_gdd_compensation <= 1:
            raise ValueError("Native return GDD compensation must lie between zero and one.")
        if not all(map(math.isfinite,(self.phase_mismatch_rad_mm,self.calibrated_qpm,self.qpm_end_to_end_sweep_rad_mm))):
            raise ValueError("Uniform phase mismatch must be finite.")
        if self.qpm_end_to_end_sweep_rad_mm and self.guide_slices < 6:
            raise ValueError("Chirped QPM requires at least six optical interaction nodes.")
        if not self.fresh and (self.calls < 2 or self.calls > self.reads):
            raise ValueError("Resident matrix replay requires 2 through reads optical probes.")
        if self.fresh:
            raise ValueError("Use the raw cold load to price fresh weights; this replay tests held weights.")
        if not (0 <= self.feedback < 1 and 0 <= self.amplifier_feedback < 1):
            raise ValueError("Feedback must be a passive field amplitude in [0,1).")

    @property
    def route_budget(self):
        if self.native_route_scenario is None:
            return None
        return scenario_budget(self.native_route_scenario,self.rf_mm,self.length_mm,self.ng_signal,self.ng_partial,
                               error_through_release=self.error_through_release,extra_native_db=self.extra_native_return_db,
                               extra_signal_db=self.extra_signal_return_db,extra_partial_db=self.extra_partial_return_db)

    @property
    def opa_return(self):
        return self.return_db if self.amplifier_return_db is None else self.amplifier_return_db

    @property
    def calibrated_qpm(self):
        return (self.phase_mismatch_rad_mm if self.calibrated_phase_mismatch_rad_mm is None
                else self.calibrated_phase_mismatch_rad_mm)

    @property
    def signal_loss(self):
        return self.native_loss_db_cm if self.signal_loss_db_cm is None else self.signal_loss_db_cm

    @property
    def partial_loss(self):
        return self.native_loss_db_cm if self.partial_loss_db_cm is None else self.partial_loss_db_cm


def configuration(raw):
    card = None
    mapped = {}
    if raw.get("material_card"):
        cards = json.loads((HERE / "materials/cards.json").read_text())
        card = cards[raw["material_card"]]
        mapping = dict(eta_sfg="eta_norm_sfg_w_inv_cm2", signal_loss_db_cm="native_signal_db_cm",
                       partial_loss_db_cm="native_idler_db_cm", pump_loss_db_cm="high_db_cm",
                       ng_signal="ng_signal", ng_partial="ng_idler", ng_pump="ng_high")
        mapped = {target: card[name] for target, name in mapping.items()}
        for name in ("beta2_signal_ps2_km", "beta2_idler_ps2_km", "beta2_high_ps2_km"):
            mapped[name] = card.get(name, 0.)
        if set(mapped) & set(raw):
            raise ValueError("A named material card fixes its optical parameters. Supply a separate physical card for an altered device.")
    keys = {field.name for field in fields(Settings)}
    extra = set(raw) - keys - {"pricing", "label", "pump_boundary"}
    if extra:
        raise ValueError(f"Unknown configuration fields {sorted(extra)}")
    return Settings(**(mapped | {k: v for k, v in raw.items() if k in keys})), card


def half_vacuum(rng, shape, fs, brightness):
    return math.sqrt(fs / (4 * brightness)) * (rng.normal(size=shape) + 1j*rng.normal(size=shape))


def pass_band(vacuum, transfer):
    return np.fft.ifft(np.fft.fft(vacuum, axis=-1) * transfer, axis=-1)


def complementary(transfer):
    power = np.abs(transfer) ** 2
    if np.max(power) > 1.000001:
        raise ValueError("A passive transfer has power above unity.")
    return np.sqrt(np.maximum(0., 1 - power))


def material(cfg):
    return ModalCoupon(length_mm=cfg.length_mm, segments=1,
                       native_db_cm=(cfg.signal_loss+cfg.partial_loss)/2, high_db_cm=cfg.pump_loss_db_cm,
                       eta=cfg.eta_sfg, ng_signal=cfg.ng_signal, ng_idler=cfg.ng_partial, ng_high=cfg.ng_pump)


def flight_margins(cfg):
    """Equivalent blank 2.2-group-index path left after the drawn active components."""
    signal_ps=200+1000/(24*132)
    flight=native_flight(cfg.rf_mm,cfg.length_mm,cfg.ng_signal,cfg.ng_partial,
                         frame_selector_mm=0. if cfg.error_through_release else 4.)
    return dict(input_lap_ps=signal_ps,partial_lap_ps=200.,input_margin_equivalent_mm=flight["signal"],
                partial_margin_equivalent_mm=flight["partial"],blank_path_ng=2.2)



def grating_phase(z, center, sweep):
    """Accumulated mismatch for a linear slope centered at z=0.5; z spans [0,1]."""
    return center*z + sweep*.5*z*(z-1)


def pair_transfer(op, signal_bin, idler_bin):
    """Centered first-order walk, full intrinsic GDD at the physical guide facets."""
    c = op.c
    mid = (op.f - 1) / 2
    fs = (signal_bin - mid) * c["pitch"] / 1000
    fi = (idler_bin - mid) * c["pitch"] / 1000
    linear = c["walk_ps"] * fs + (c["walk_ps"]-c["idler_walk_ps"]) * fi
    gs, gi, gp = op.guide_gdd
    # q is the physical quadratic phase accumulated by a propagating mode.
    qs = .5*gs*(2*np.pi*fs)**2
    qi = .5*gi*(2*np.pi*fi)**2
    qp = .5*gp*(2*np.pi*(fs+fi))**2
    mismatch = qp-qs-qi+getattr(op,"program_qpm_phase",0.)
    # Compiled return phases count t complete signal visits and V-t idler
    # visits, where the last is a release. The field is generated midway in
    # visit t; this correction converts those reference planes to the facets.
    sweep = getattr(op,"grating_sweep_phase",0.)
    if sweep:
        z,w = np.polynomial.legendre.leggauss(40)
        return sum(weight*.5*np.exp(-1j*(2*np.pi*linear*(pos-.5)
                   +grating_phase(pos,mismatch,sweep))) for pos,weight in zip((z+1)/2,w))
    return np.sinc(linear + mismatch/(2*np.pi))*np.exp(-.5j*mismatch)


def material_compiler():
    import inspect
    import stationary
    original = inspect.getsource(stationary.compile_stationary)
    old = "np.sinc(.001*c['pitch']*((z[None,:]-mid)*c['walk_ps']+(rr-mid)*(c['walk_ps']-c['idler_walk_ps'])))"
    if original.count(old) != 1:
        raise RuntimeError("Archived phase-matching compiler changed.")
    namespace = dict(vars(stationary), pair_transfer=pair_transfer)
    exec(compile(original.replace(old, "pair_transfer(op,z[None,:],rr)"), "two-dimensional material aperture", "exec"), namespace)
    return namespace["compile_stationary"]


def guide_steps(cfg,native_omega,pump_omega,idler_walk,pump_walk,quadratic):
    # Gauss-Legendre nodes integrate each oscillatory weak-conversion amplitude
    # much more accurately than three equal midpoints. At finite conversion
    # each interaction is a reversible, photon-normalized three-wave step.
    # The physical path and optical absorption between nodes stay positive.
    if cfg.integrator=="gauss":
        nodes, weights=np.polynomial.legendre.leggauss(cfg.guide_slices)
        nodes, weights=(nodes+1)/2,weights/2
    else:
        weights=np.full(cfg.guide_slices,1/cfg.guide_slices)
        nodes=(np.arange(cfg.guide_slices)+.5)/cfg.guide_slices
    intervals=np.diff(np.r_[0., nodes, 1.])
    linear=[]
    loss=np.array([cfg.signal_loss,cfg.partial_loss,cfg.pump_loss_db_cm])*cfg.length_mm/10
    for j,distance in enumerate(intervals):
        # A fixed linear delay centers the two external packets in the guide.
        # Quadratic phase is propagated at both facets and in every native lap.
        walk_distance=distance-.5 if j in (0,len(intervals)-1) else distance
        attenuation=10**(-loss*distance/20)
        qs,qi,qp=quadratic
        signal=(attenuation[0]*np.exp(-1j*distance*qs) if np.any(qs) else attenuation[0])
        partial=attenuation[1]*np.exp(-1j*(walk_distance*idler_walk*native_omega+distance*qi))
        pump=attenuation[2]*np.exp(-1j*(walk_distance*pump_walk*pump_omega+distance*qp))
        linear.append((signal,partial,pump))
    return weights,linear


class MatrixCore(tile.MaterialBanks):
    """Compile signal and idler paths separately and propagate loss on each mixing slice."""
    def __init__(self, config, weights, seed):
        cfg = self.settings
        guide = material(cfg)
        # The archived common-loss constructor adds one mean guide loss to each
        # native route and to the effective conversion plane. Undo the difference
        # in each compiled native route. After compile the physical routes exclude
        # the guide, whose loss is applied by the split-step solver below.
        c = dict(config, slices=cfg.guide_slices, return_db=cfg.return_db, u_ret=cfg.feedback)
        # A named route replaces the original lump at this actual RF and guide
        # length. Independent extra_* losses (for example an inserted GDD
        # trim) stay additive and are never mistaken for part of the route.
        budget = cfg.route_budget
        arm_extra = (budget["replay_overrides"] if budget is not None else
                     dict(extra_native_return_db=cfg.extra_native_return_db,extra_signal_return_db=cfg.extra_signal_return_db,
                          extra_partial_return_db=cfg.extra_partial_return_db))
        for key in ("lap_db", "idler_db", "last_signal_return_db", "last_idler_return_db"):
            arm = "partial" if key in ("idler_db","last_idler_return_db") else "signal"
            c[key] += arm_extra["extra_native_return_db"] + arm_extra[f"extra_{arm}_return_db"]
            if c[key] < 0:
                raise ValueError("Requested change makes a native route active.")
        compiler = dict(c)
        compiler["lap_db"] += (cfg.signal_loss - guide.native_db_cm) * cfg.length_mm / 10
        compiler["idler_db"] += (cfg.partial_loss - guide.native_db_cm) * cfg.length_mm / 10
        self.guide_gdd = cfg.length_mm/1e6*np.array([cfg.beta2_signal_ps2_km,cfg.beta2_idler_ps2_km,cfg.beta2_high_ps2_km])
        self.program_qpm_phase = cfg.calibrated_qpm*cfg.length_mm
        self.grating_sweep_phase = cfg.qpm_end_to_end_sweep_rad_mm*cfg.length_mm
        passive_gdd = dispersion_budget(cfg)
        for arm,key,gdd in zip(("signal","partial"),("return_signal_gdd_ps2","return_idler_gdd_ps2"),self.guide_gdd):
            estimated = passive_gdd[arm]["calibrated_gdd_ps2_per_spool"] if passive_gdd else 0.
            compiler[key] = c.get(key,0.)+gdd*(1-cfg.native_gdd_compensation)+estimated
        super().__init__(compiler, weights, seed, coupon=guide)
        self.ds = 10**(-c["lap_db"]/20)
        self.di = 10**(-c["idler_db"]/20)
        self.c["lap_db"] = c["lap_db"]
        self.c["idler_db"] = c["idler_db"]
        if not np.isclose(self.slope, strength(guide, c["pitch"]), rtol=1e-12, atol=0):
            raise RuntimeError("Wrong repetition period in three-wave coupling.")
        self.guide_power = 10**(-cfg.length_mm/100*np.array([cfg.signal_loss,cfg.partial_loss]))
        mid=(self.f-1)/2
        delta=.001*c["pitch"]
        native_omega=2*np.pi*(self.freq-mid)*delta
        pump_omega=2*np.pi*(self.freq-2*mid)*delta
        qs,qi,qp=(.5*g*w**2 for g,w in zip(self.guide_gdd,(native_omega,native_omega,pump_omega)))
        self.weights, self.linear_steps = guide_steps(cfg,native_omega,pump_omega,self.c["idler_walk_ps"],
                                                      self.c["walk_ps"],(qs,qi,qp))
        self.qpm_phases = None
        if self.program_qpm_phase or cfg.phase_mismatch_rad_mm or self.grating_sweep_phase:
            if cfg.integrator=="gauss":
                z=(np.polynomial.legendre.leggauss(cfg.guide_slices)[0]+1)/2
            else:
                z=(np.arange(cfg.guide_slices)+.5)/cfg.guide_slices
            self.qpm_phases=tuple(np.exp(-1j*grating_phase(z,center,self.grating_sweep_phase))
                                  for center in (cfg.phase_mismatch_rad_mm*cfg.length_mm,self.program_qpm_phase))
        # Guide GDD was included in return curvature for the compiler only.
        # Apply it physically in the guide once while preserving other native
        # return phases, including the actual final return.
        self.s_drift *= np.exp(1j*qs)
        self.i_drift *= np.exp(1j*qi)
        if cfg.native_gdd_compensation and np.any(self.guide_gdd[:2]):
            self.static_dispersive = True
        # self.s_drift and self.i_drift now have the calibrated passive
        # curvature and separately budgeted guide compensation. Select the
        # as-built curvature only on held-out vectors, after cold calibration.
        self.passive_drift_states = None
        if passive_gdd and any(b["unknown_gdd_ps2_per_spool"] for b in passive_gdd.values()):
            calibrated=(self.s_drift,self.i_drift)
            actual=tuple(drift*np.exp(-.5j*passive_gdd[arm]["unknown_gdd_ps2_per_spool"]*native_omega**2)
                         for arm,drift in zip(("signal","partial"),calibrated))
            self.passive_drift_states=(actual,calibrated)
            self.static_dispersive=True
        self.branch_rng = np.random.default_rng(seed + 0xDB5)
        self._training = False

    def one_mix(self, s, i, p):
        def linear_step(transfers):
            for field, transfer in zip((s,i,p),transfers):
                if np.isscalar(transfer):
                    field *= transfer
                else:
                    field[:] = pass_band(field,transfer)
        qpm = self.qpm_phases[int(self._training)] if getattr(self,"qpm_phases",None) is not None else None
        for step,(weight, transfers) in enumerate(zip(self.weights,self.linear_steps)):
            linear_step(transfers)
            s *= weight
            i *= weight
            p *= weight
            # Use a local high-mode phase only in the nonlinear Hamiltonian.
            # The grating cannot rotate a freely transmitted pump's phase.
            if qpm is not None:
                p *= qpm[step]
            bank.propagate(s.size,s,i,p,self.c.get("rk_substeps",1))
            if qpm is not None:
                p *= qpm[step].conjugate()
            s /= weight
            i /= weight
            p /= weight
        linear_step(self.linear_steps[-1])

    def ingress(self, native):
        if self._training:
            return super().ingress(native)
        # Propagate actual input fluctuations and complete each splitter with
        # independent vacuum at its unused ports. Adding full independent
        # vacuum to every fan-out after an input OPA double-counts its input.
        if self.L != self.g or self.g != 2 or not self.c.get("carry_native_tails"):
            raise ValueError("This physical noise model implements the two-way stationary splitter.")
        vac = lambda shape: half_vacuum(self.branch_rng, shape, self.FS, self.bright)
        edge = self.c["edge_ps"] * self.c["pitch"] / 1000
        a = rotation(self.u,edge)
        unused = vac(native.shape)
        duplicated = (np.roll(native+unused, -self.FS, axis=-1)*np.cos(a) + (native-unused)*np.sin(a))/np.sqrt(2)
        odd_port = vac(native.shape)
        paths = np.stack([(duplicated+odd_port)/np.sqrt(2),
                          np.roll((duplicated-odd_port)/np.sqrt(2), self.FS//2, axis=-1)],axis=2)
        dft = np.array([[1,1],[1,-1]])/np.sqrt(2)
        grouped = np.einsum("haj,vhjt->vhat",self.mix@dft,paths,optimize=True)
        grouped = np.roll(grouped, round(self.uclock*self.FS), axis=-1)
        v,h,g,ns = grouped.shape
        unused = vac((v,h,h,g,ns))
        # Project away the uniformly-split input mode at each input rail.
        fan = grouped[:,None]/np.sqrt(h) + unused - np.mean(unused,axis=1,keepdims=True)
        capture = np.sin(rotation(self.u+self.span_delay,edge))*np.cos(rotation(self.u-1,edge))
        transfer = capture*self.port
        return self.norm*(fan.reshape(v,self.sites,ns)*transfer + vac((v,self.sites,ns))*complementary(transfer))

    def passive_return(self, field, arm, amplitude, training):
        field *= amplitude
        if not training:
            # Lump guide loss vacuum at its exit after each weak DFG visit.
            # OPA internal low-mode loss vacuum is explicitly added per slice.
            sigma = math.sqrt(max(0.,1-amplitude**2*self.guide_power[arm]))
            field += self.norm*sigma*half_vacuum(self.branch_rng, field.shape, self.FS, self.bright)
        return field


def native_flow():
    # Retain the archived stationary timing, circulation, depleted pump return
    # and emission. The verified substitutions insert each passive reservoir
    # exactly once and expose the already accumulated input/return powers.
    import inspect
    import textwrap
    source = textwrap.dedent(inspect.getsource(bank.NativeBanks.flow))
    changes = [
        ("s=self.ingress(x);i=np.zeros_like(s);energy=incident=left=outside=overlap=0.;new=[]",
         "s=self.ingress(x);i=np.zeros_like(s);energy=incident=left=outside=overlap=peak=0.;new=[]"),
        ("incident+=np.sum(abs(p)**2)/(v*fs)",
         "ppower=np.abs(p)**2;incident+=np.sum(ppower)/(v*fs);peak=max(peak,float(np.max(ppower)))"),
        ("if c['source_vacuum'] and not training:s+=vac()",
         "if c['source_vacuum'] and not training:i+=vac()/np.sqrt(2)"),
        ("s*=self.ds;i*=self.di", "s=self.passive_return(s,0,self.ds,training);i=self.passive_return(i,1,self.di,training)"),
        ("if c['source_vacuum']:s+=np.sqrt(1-self.ds**2)*vac()", "pass"),
        ("s=self.next_signal_slot(s)*self.last_ds;i*=self.last_di",
         "s=self.passive_return(self.next_signal_slot(s),0,self.last_ds,training);i=self.passive_return(i,1,self.last_di,training)"),
        ("dict(pump=energy/", "dict(inside_pump_optical_pj=incident/self.slope,exit_pump_optical_pj=left/self.slope,"
                            "actual_peak_guide_pump_w=peak/(self.slope*(1000/c['pitch'])),pump=energy/"),
    ]
    for before, after in changes:
        if source.count(before)!=1:
            raise RuntimeError(f"Archived propagation changed near {before!r}")
        source = source.replace(before,after)
    code = {}
    exec(compile(source,"stationary native propagation with explicit passive ports","exec"),vars(bank),code)
    return code["flow"]


compiled_flow = native_flow()


def opa_output_vacuum(opa,rng,shape):
    source=half_vacuum(rng,shape,opa.fs,opa.c.bright)
    return pass_band(source,complementary(opa.out_filter*opa.at_out))


class Array(tile.wave.RestoredBank, MatrixCore):
    def __init__(self, config, weights, seed, *, o, ch, settings, records):
        self.settings = cfg = settings
        o = replace(o, return_db=cfg.opa_return, reservoir_reads=cfg.amplifier_reads, coupling=cfg.amplifier_feedback)
        super().__init__(config, weights/10**(cfg.input_db/20), seed, o=o, ch=ch)
        self.stage=len(records)+1
        self.rec = dict(weight_source_optical_pj=[], weight_incident_optical_pj=[], weight_exit_optical_pj=[],
                        signal_optical_pj=[], row_reservoir_trace=[], input_reservoir_trace=[], max_guide_pump_w_by_vector=[],
                        peak_compiled_pump_field_before_trim=float(np.max(np.abs(self.pumps))), coupling_per_pj=self.slope)
        drive_peak=self.rec["peak_compiled_pump_field_before_trim"]*10**(cfg.mask_db/20)
        self.rec["programmed_matrix_cold_peak_pump_w"]=drive_peak**2/(self.slope*(1000/self.c["pitch"]))
        records.append(self.rec)
        self.front=None
        self.input_rng=np.random.default_rng(seed+83321)
        if cfg.input_db:
            gain=10**(cfg.input_db/10)
            fc=replace(self.gain_cell.c,gain_db=cfg.input_db,cap_db=cfg.input_db,trim_db=0)
            fo=replace(o,length_mm=cfg.input_mm,pump_excess_db=0,fit_depletion=(gain-1)*1024/(8*132))
            self.front=UnfilteredPump(fc,seed+15677,opa=fo)
            self.front.out_filter=np.ones_like(self.front.out_filter)
        from ledger import opa_meter
        self.rec["row"]=opa_meter(self.gain_cell)
        self.rec["input"]=opa_meter(self.front) if self.front is not None else None
        for label, cell in (("row",self.gain_cell),("input",self.front)):
            if cell is not None:
                self.rec[f"{label}_cold_peak_pump_w"] = cell.r**2/(cell.slope_opa*cell.T)

    def flow(self, x, ret, mean, rng, training=False):
        self._training=training
        if getattr(self,"passive_drift_states",None) is not None:
            self.s_drift,self.i_drift=self.passive_drift_states[int(training)]
        if not training:
            self.rec["signal_optical_pj"].append(float(np.sum(abs(x)**2)*self.bright*HPJ/self.FS))
            if self.stage==1:
                x=x+half_vacuum(self.input_rng,x.shape,self.FS,self.bright)
        if self.front is not None:
            if training:
                inc=np.full(x.shape[:-1],self.front.r,dtype=complex)
                x,_,_=self.front.march(x,inc,self.input_rng,False)
            else:
                x,_,_,_,_=self.front.amplify(x,None,self.input_rng)
                x+=opa_output_vacuum(self.front,self.input_rng,x.shape)
                self.rec["input_reservoir_trace"].append(self.front.ledger[-1])
        y,new,stats=compiled_flow(self,x,ret,mean,rng,training)
        if not training:
            # Complete loss of the terminal row-combiner port and timed extraction.
            c=self.c
            edge=c["edge_ps"]*c["pitch"]/1000
            last=1/self.walk_den if self.final_return else 0.
            opened=np.sin(rotation(self.u+.5*edge,edge))*np.cos(rotation(self.u-1-self.span_delay-last-.5*edge,edge))
            floor=10**(-c["reset_db"]/10)
            transfer=self.port*np.sqrt(floor+(1-floor)*opened**2)
            y+=half_vacuum(self.branch_rng,y.shape,self.FS,self.bright)*complementary(transfer)
            self.rec["weight_source_optical_pj"].append(float(stats["pump"]*.25))
            if ret is None:
                self.rec["weight_direct_optical_pj"]=float(stats["direct_launch"]*.25)
            self.rec["weight_incident_optical_pj"].append(float(stats["inside_pump_optical_pj"]))
            self.rec["weight_exit_optical_pj"].append(float(stats["exit_pump_optical_pj"]))
            self.rec["max_guide_pump_w_by_vector"].append(float(stats["actual_peak_guide_pump_w"]))
        return y,new,stats

    def amplifier(self, raw, state, rng):
        y,clean,recovered,cost,ase,spill=super().amplifier(raw,state,rng)
        self.rec["row_reservoir_trace"].append(self.gain_cell.ledger[-1])
        c=self.c
        edge=c["output_shutter_ps"]*c["pitch"]/1000
        margin=c.get("restorer_read_margin_ps",0.)*c["pitch"]/1000
        z=np.clip(np.minimum(self.u+margin,1+margin-self.u)/edge,0,1)
        floor=10**(-c.get("read_extinction_db",40.)/10)
        shutter=np.sqrt(floor+(1-floor)*np.sin(.5*np.pi*z)**2)
        y+=opa_output_vacuum(self.gain_cell,self.branch_rng,y.shape)*shutter
        y+=half_vacuum(self.branch_rng,y.shape,self.FS,self.bright)*complementary(shutter)
        return y,clean,recovered,cost,ase,spill


def run(raw, *, checkpoint=None):
    from functools import partial
    from ledger import Pricing, price_stage
    from pricing_bridge import reprice_document
    import stationary
    settings,card=configuration(raw)
    flight=flight_margins(settings)
    options=json.loads((TRAINING.parent/"rf9-selected-heldout-L2.json").read_text())["options"]
    options.update(calls=settings.calls,seed=settings.seed,gain=settings.row_db,cap=settings.row_db,
                   opa_length=settings.row_mm,bright=settings.brightness,mask_db=settings.mask_db,
                   reads=settings.reads,challenge=settings.challenge,return_loss=settings.opa_return,
                   rf_mm=settings.rf_mm,rf_group=settings.rf_group)
    records=[]
    resume_options={}
    if checkpoint is not None:
        saved=checkpoint.load()
        if saved is not None:
            fields,truth,entry,meter=saved
            records.append(meter)
            resume_options["first_stage"]=(fields,truth,entry)
        resume_options["save_first_stage"]=lambda fields,truth,entry: checkpoint.save(fields,truth,entry,records[0])
    def propagation_progress(message, **kwargs):
        parts=message.split(", ")
        if message.startswith("Completed stage ") and len(parts)==4:
            print(", ".join((parts[0],parts[1],parts[3])),**kwargs)
        else:
            print(message,**kwargs)
    with patch.object(tile.wave,"RestoredBank",partial(Array,settings=settings,records=records)), \
         patch.object(stationary,"compile_stationary",material_compiler()), \
         patch.object(tile.wave,"print",propagation_progress,create=True):
        result=tile.wave.run(SimpleNamespace(**options),**resume_options)
    for index,(stage,record) in enumerate(zip(result["stages"],records)):
        record.update(native_signal_optical_pj=float(np.mean(record["signal_optical_pj"])),
                      rf_line_pj=stage["gate_pj"]*.65,issue_ns=result["issue_ns"],macs=1024**2,stage=index+1,
                      rf_driver_channels=2*math.ceil(128/settings.rf_group)+2*math.ceil(8/settings.rf_group))
        stage["raw_meter"]=record
        stage["ledger"]=price_stage(record,weights_reads=settings.reads,amplifier_reads=settings.amplifier_reads,
                                    pricing=Pricing.for_config(raw))
        stage["fj_mac"]=stage["ledger"]["total_fj_mac"]
        stage["matrix_row_rf_at_legacy_planes_pj"]=stage.pop("pj_vector")
        stage["matrix_row_rf_measured_burst_at_legacy_planes_pj"]=stage.pop("actual_burst_including_cold_restorer_pj")
    document = dict(status="ok",solver_version="material-2",settings=asdict(settings),material=card,flight=flight,stages=result["stages"],
                issue_ns=result["issue_ns"],rate_TOPS=result["timing_tops"],rf_driver=result["rf_drive"],
                native_isometry=result["native_isometry"],active_pump_addresses=result["active_pump_addresses"],
                number_of_matrix_guides=result["programmed_guides"],visits=result["visits"])
    document.update(native_route_budget=settings.route_budget,error_through_release=settings.error_through_release,
                    passive_dispersion=dispersion_budget(settings))
    return reprice_document(document)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pump-boundary", choices=("on_chip","electrical"),
                        help="override the configured pump reference plane")
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    if args.pump_boundary:
        cfg["pump_boundary"]=args.pump_boundary
    start=time.monotonic()
    try:
        with np.errstate(over="raise",invalid="raise"):
            result=run(cfg)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        result={"status":"rejected","rejected":str(exc),"settings":cfg}
        if cfg.get("native_route_scenario") is not None:
            try:
                physical,_=configuration(cfg)
                result.update(native_route_budget=physical.route_budget,error_through_release=physical.error_through_release,
                              flight=flight_margins(physical),passive_dispersion=dispersion_budget(physical))
            except (ValueError,ArithmeticError):
                pass  # Invalid route geometry already has its rejection reason.
    result["elapsed_seconds"]=time.monotonic()-start
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    tmp.replace(args.out)
    if result["status"]=="ok":
        priced=", ".join(f"{stage['fj_mac']:.3f}" for stage in result["stages"])
        print(args.out,"ok, priced two-stage fJ/MAC",priced,flush=True)
    else:
        print(args.out,"rejected",result["rejected"],flush=True)


if __name__=="__main__":
    main()
