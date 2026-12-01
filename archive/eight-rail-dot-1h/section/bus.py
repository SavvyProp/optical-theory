"""Split-step, depleted three-wave DFG on the archived 24 GHz row-bus design.

Spectral packet amplitudes are square roots of pJ per 41.67 ps period.
The native field normalization is the archived native isometry. Each restored
output is compared against the corresponding row of a normalized 1024-square
matrix. Unoccupied signal, idler and pump frequencies can participate.
"""
import argparse
import ctypes
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent.parent
sys.path.insert(0, str(ARCHIVE / "eight-rail-long-guides"))
from rows import native_encoder, response, mismatch

F, WIDTH, RAILS = 132, 128, 8
PITCH = .024
E_PH = 6.62607015e-34 * 299792458/1.542e-6 * 1e12
CARDS = json.loads((ARCHIVE/"eight-rail-energy-3h/materials/cards.json").read_text())
U = native_encoder()


@dataclass(frozen=True)
class Config:
    length_mm: float = 10.
    rows: int = 1
    depth: int = 8
    gain_db: float = 40.
    material: str = "reference_low_loss_fig2_gvd"
    brightness: float = 500000.
    samples: int = 512
    nodes: int = 40
    mid_loss_db: float = .15
    input_excess_db: float = 0.
    output_excess_db: float = 0.
    filter_er_db: float = 30.
    output_filter_er_db: float = 30.
    return_db: float = 1.7
    return_field: float = .8
    reads: int = 96
    jitter_rad: float = 0.
    noise: bool = False
    seed: int = 1002881
    output_rail: int = 0
    groups: int = 5
    calls: int = 4
    challenge: str = "dense"
    calibration_scale: float = 1.
    # With "through" the final stage emits the leakage of each selected
    # bus in addition to its desired outputs. A distinct WDM receiver
    # projection downstream must be evaluated for coherent full-rail use.


@lru_cache(maxsize=1)
def load_kernel():
    source = ARCHIVE/"2026-11-29-mvm-design-search/results/native-dfg-15min/loaded/threewave.c"
    dest = Path("/tmp") / ("eight-rail-dot-threewave-" + hashlib.sha256(source.read_bytes()).hexdigest()[:12]+".so")
    if not dest.exists():
        temporary = dest.with_suffix(".%d.so" % os.getpid())
        subprocess.run(["cc", "-O3", "-std=c11", "-fPIC", "-shared", str(source), "-o", str(temporary)],check=True)
        temporary.replace(dest)
    lib = ctypes.CDLL(str(dest))
    function = lib.propagate
    function.argtypes = [ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    function.restype = None
    return function


def to_time(a):
    return fft.ifft(a, axis=-1, norm="forward", workers=1)


def to_spectrum(a):
    return fft.fft(a, axis=-1, norm="forward", workers=1)


def powers(a):
    return np.sum(abs(a)**2, axis=-1)


class Propagator:
    def __init__(self, config, qpm, point_count=None, periods=1):
        self.c = config
        self.material = CARDS[config.material]
        m = config.samples
        ns = np.fft.fftfreq(m)*m/periods
        self.native_indices = np.arange(F) - F//2
        self.nid = (self.native_indices*periods) % m
        # The signal/idler carrier is half a tooth above the physical band
        # center. Pump is one tooth above the band center so p=s+i exactly.
        ws = (ns+.5) * (2*np.pi*PITCH)
        wp = (ns+1) * (2*np.pi*PITCH)
        card = self.material
        qs = (card["ng_signal"]-card["ng_high"])/.299792458*ws + .5e-6*card["beta2_signal_ps2_km"]*ws**2
        qi = (card["ng_idler"]-card["ng_high"])/.299792458*ws + .5e-6*card["beta2_idler_ps2_km"]*ws**2
        qp = .5e-6*card["beta2_high_ps2_km"]*wp**2
        self.kprime = [qs, qi, qp]
        self.loss = np.array([card["native_signal_db_cm"],card["native_idler_db_cm"],card["high_db_cm"]])*np.log(10)/200
        self.qpm = np.array(qpm)
        nodes, weights = np.polynomial.legendre.leggauss(point_count or config.nodes)
        self.z = (nodes+1)/2*config.length_mm
        self.dist = np.diff(np.r_[0.,self.z,config.length_mm])
        # kappa in (sqrt(pJ)*mm)^-1; S, I in native sqrt(pJ), high P
        # is rescaled by 1/sqrt(2) for symmetric photon-normalized equations.
        self.steps = weights/2*config.length_mm*np.sqrt(2*card["eta_norm_sfg_w_inv_cm2"]/(4/PITCH))/10
        self.phase = [np.exp((1j*q-a)*self.dist[:,None]) for q,a in zip(self.kprime,self.loss)]
        self.phase_out = [np.exp(-1j*q*config.length_mm) for q in self.kprime]

    def run(self, signal, idler, pump):
        # Arrays (calls, spatial paths, spectral samples) at their actual ports.
        s = np.asarray(signal, complex).copy()
        i = np.asarray(idler, complex).copy()
        p = np.asarray(pump, complex)/np.sqrt(2)
        kernel = load_kernel()
        for ix, (z, strength) in enumerate(zip(self.z, self.steps)):
            local_phase = np.exp(-1j * self.qpm*z)[None,:,None]
            st = np.ascontiguousarray(to_time(s*self.phase[0][ix])*strength)
            it = np.ascontiguousarray(to_time(i*self.phase[1][ix])*strength)
            pt = np.ascontiguousarray(to_time(p*self.phase[2][ix])*strength*local_phase)
            kernel(st.size, st.ctypes.data, it.ctypes.data, pt.ctypes.data, 1)
            s, i, p = (to_spectrum(st)/strength, to_spectrum(it)/strength,
                       to_spectrum(pt)*local_phase.conj()/strength)
        return tuple(a*self.phase[ind][-1]*self.phase_out[ind] * (np.sqrt(2) if ind==2 else 1)
                     for ind,a in enumerate((s,i,p)))


def rng_fields(c, nuisance_seed=0):
    rng = np.random.default_rng(np.random.SeedSequence([c.seed,c.output_rail,100]))
    w = rng.normal(size=(WIDTH,RAILS*WIDTH))
    w /= np.linalg.norm(w,axis=1,keepdims=True)
    x = np.random.default_rng(np.random.SeedSequence([c.seed,20+nuisance_seed])).normal(size=(c.calls, RAILS*WIDTH))
    if c.challenge == "focus":
        # A full row-isometric matrix can map this exact native input to one
        # bright coordinate. Keep the other rows in the orthogonal complement.
        bases=np.linalg.qr(w.T)[0].T
        w=bases
        x[0]=w[0]*np.sqrt(RAILS*WIDTH)
    elif c.challenge == "aligned":
        # Valid row-normalized coherent rank-one block, including output dark
        # slots and maximum constructive interference of the native encoder.
        w[:] = w[0]
        x[0]=w[0]*np.sqrt(RAILS*WIDTH)
    elif c.challenge == "cancel":
        # Pair equal input blocks and opposite logical matrix blocks. Other
        # probes retained as ordinary independent inputs for a stable denominator.
        for rail in range(0,RAILS,2):
            sl=slice(rail*WIDTH,(rail+1)*WIDTH)
            sr=slice((rail+1)*WIDTH,(rail+2)*WIDTH)
            w[:,sr]=-w[:,sl]
            x[0,sr]=x[0,sl]
        w/=np.linalg.norm(w,axis=1,keepdims=True)
    elif c.challenge != "dense":
        raise ValueError(c.challenge)
    real_inputs = x.reshape(c.calls,RAILS,WIDTH)
    return x,w,np.einsum("ij,crj->cri",U,real_inputs), (x@w.T)@U.T


def select(c):
    if F % c.rows or RAILS % c.depth or c.samples<394 or c.reads<1:
        raise ValueError("Unsupported band, bus length or grid.")
    groups=F//c.rows
    # Number is a cap only; an even stratified panel covers the extremes.
    return np.unique(np.round(np.linspace(0,groups-1,min(groups,c.groups))).astype(int))


def carrier_response(c, qpm_group):
    if qpm_group == 1:
        return response(CARDS[c.material],c.rows,c.length_mm)
    if c.rows != 1 or F % qpm_group != 0:
        raise ValueError("Group-center poling requires one row per occupied physical bus and equal carrier groups.")
    card = CARDS[c.material]
    freqs = (np.arange(F) - (F-1)/2)*PITCH
    centers = np.repeat(freqs.reshape(-1,qpm_group).mean(axis=1),qpm_group)
    dk = mismatch(freqs[None,:],freqs[:,None],card) - mismatch(0.,centers,card)[:,None]
    ls,li,lp = (card[k]*np.log(10)/200 for k in ("native_signal_db_cm","native_idler_db_cm","high_db_cm"))
    z = c.length_mm*(1j*dk - ls-lp+li)
    envelope = np.exp(-li*c.length_mm)*np.expm1(z)/z
    return np.sqrt(card["eta_norm_sfg_w_inv_cm2"]*(c.length_mm/10)**2/(4/PITCH))*envelope


def construction(c, selection, w, output_preemphasis=None, *, encoded_weights=None, qpm_group=1):
    h = carrier_response(c,qpm_group)
    final_groups = RAILS//c.depth
    # (output group, residue, sub-bus) labels every disjoint section per rail.
    paths = [(group, residue, subbus) for group in selection for residue in range(c.rows) for subbus in range(final_groups)]
    group = np.array([r[0] for r in paths])
    residue = np.array([r[1] for r in paths])
    subbus = np.array([r[2] for r in paths])
    k = group[:,None]*c.rows+np.arange(c.rows)
    js = residue[:,None]+np.arange(0,F,c.rows)
    qadd = (k[:,:,None]+js[:,None,:]-F) % c.samples
    native_k = (k-F//2)%c.samples
    native_j = (js-F//2)%c.samples
    hpair = h[k[:,:,None],js[:,None,:]]
    center = mismatch((js.mean(axis=1)-(F-1)/2)*PITCH,(k.mean(axis=1)-(F-1)/2)*PITCH,CARDS[c.material])
    if qpm_group > 1:
        fixed_k = (group//qpm_group)*qpm_group+(qpm_group-1)/2
        center = mismatch(0.,(fixed_k-(F-1)/2)*PITCH,CARDS[c.material])
    npath = len(paths)
    pi = np.arange(npath)
    fanout = RAILS*F//c.rows
    fanin = c.rows*final_groups
    field_projection = 10**(-c.gain_db/20)
    scale = np.sqrt(fanout*fanin)*field_projection * 10**((c.input_excess_db+c.output_excess_db)/20)
    through = 10**(-(c.mid_loss_db+CARDS[c.material]["native_idler_db_cm"]*c.length_mm/10)/20)
    param = dict(paths=paths, pi=pi, k=k,j=js,p_lookup=qadd, native_k=native_k,native_j=native_j,
                 subbus=subbus, through=through, fanout=fanout, fanin=fanin,final_groups=final_groups)
    if qpm_group > 1:
        param['fixed_output_center'] = fixed_k
    if encoded_weights is None:
        coeffs = np.asarray([(U@w[:,r*WIDTH:(r+1)*WIDTH])@U.T for r in range(RAILS)])
    else:
        coeffs = np.asarray(encoded_weights)
        if coeffs.shape != (RAILS,F,F):
            raise ValueError("An encoded mask requires input rail, output tooth and input tooth axes.")
    if output_preemphasis is not None:
        coeffs = coeffs * np.asarray(output_preemphasis).reshape(1,F,1)
    pump = np.zeros((c.depth,npath,c.samples),complex)
    for s in range(c.depth):
        part = subbus*c.depth+s
        weights = coeffs[part[:,None,None],k[:,:,None],js[:,None,:]]
        pump[s][pi[:,None,None],qadd] = c.calibration_scale*scale*weights/(through**(c.depth-1-s)*hpair)
    return Propagator(c,center), param, pump


def cnoise(rng,shape):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))*np.sqrt(E_PH/4)


def simulate(c, nuisance_seed=0, return_arrays=False):
    tic=time.monotonic()
    selection=select(c)
    x,w,inputs,ideal = rng_fields(c,nuisance_seed)
    op, layout, pumps = construction(c,selection,w)
    k,j, pi, subbus= (layout[key] for key in ("k","j","pi","subbus"))
    xfactor=np.sqrt(E_PH*c.brightness)/np.sqrt(layout["fanout"]) * 10**(-c.input_excess_db/20)
    selected=(selection[:,None]*c.rows+np.arange(c.rows)[None,:]).ravel()
    # Physical integer indices. Never wrap a first-order emitted product onto
    # a native carrier. A larger sampling grid tests higher mixing orders.
    ndi=layout["native_k"]
    adjacency = np.abs(np.fft.fftfreq(c.samples)*c.samples+F//2 - (k[:,0,None]+(c.rows-1)/2))
    distance = np.maximum(0.,adjacency-(c.rows-1)/2)
    def filter_field(er):
        return np.where(distance<.01,1.,10**(-er/20)/np.maximum(1.,distance)**2)
    middle=(filter_field(c.filter_er_db) if c.filter_er_db >= 0 else np.ones_like(distance))*10**(-c.mid_loss_db/20)
    final=filter_field(c.output_filter_er_db)
    normalized_modes=F//c.rows
    # An ideal linear passive WDM has exactly normalized acceptance over all
    # spatial inputs at each frequency. Model inter-group leaks with inverse-square wings.
    full_first=(np.arange(normalized_modes)*c.rows)[:,None]
    full_dist=np.maximum(0.,np.abs(np.arange(F)[None,:]-(full_first+(c.rows-1)/2))-(c.rows-1)/2)
    accept=np.where(full_dist<.01,1.,10**(-c.output_filter_er_db/20)/np.maximum(1.,full_dist)**2)
    norm=np.sqrt(np.sum(accept**2,axis=0))
    pairs=np.zeros((c.calls,len(pi),c.samples),complex)
    actual=pairs.copy()
    rng=np.random.default_rng(np.random.SeedSequence([c.seed,1000+nuisance_seed,c.output_rail]))
    if c.noise: actual += cnoise(rng,actual.shape)
    energy=0.; cold=0.; hot=np.zeros(c.calls);peak=0.; inband_energy=0.; total_gen=0.
    depleted=0.; residual_powers=0.; spectral_spread=0.; max_pump_change=0.; max_residual_tolerance=0.
    for s in range(c.depth):
        part=subbus*c.depth+s
        signal=pairs.copy()
        signal[:,pi[:,None],layout["native_j"]]=inputs[:,part[:,None],j]*xfactor
        vp=np.broadcast_to(pumps[s],actual.shape)
        if c.noise: signal+=cnoise(rng,signal.shape)
        if s:
            actual*=middle[None,:,:]
            if c.noise: actual+=cnoise(rng,actual.shape)*np.sqrt(1-abs(middle)**2)[None,:,:]
        if c.jitter_rad:
            actual*=np.exp(1j*rng.normal(scale=c.jitter_rad,size=(c.calls,len(pi),1)))
        prior=actual
        _,actual,pout=op.run(signal,actual,vp)
        attenuation=10**(-CARDS[c.material]["native_idler_db_cm"]*c.length_mm/10/20)
        generated=actual-prior*attenuation
        total_gen+=float(powers(generated).sum())
        inband_energy+=float((abs(generated[:,pi[:,None],ndi])**2).sum())
        guided_in=powers(pumps[s]); e0=float(guided_in.sum())
        energy+=e0
        peak=max(peak,float(np.max(abs(to_time(pumps[s]))**2)*PITCH))
        cold+=e0/(1-c.return_field**2)
        # Coherent return and the measured loaded pump from this actual vector.
        recovered=pout*10**(-c.return_db/20)
        expected_free=vp*10**(-CARDS[c.material]["high_db_cm"]*c.length_mm/10/20)
        hot+=powers(vp-c.return_field*recovered).sum(axis=1)/(1-c.return_field**2)
        free=powers(expected_free)
        exit_p=powers(pout)
        depleted+=float((free-exit_p).sum())
        residual_powers+=float(free.sum())
        spectral_spread+=float((abs(pout-expected_free)**2).sum())
        max_pump_change=max(max_pump_change,float(np.max(abs(free-exit_p)/np.maximum(free,1e-12))))
    natural_field=np.sqrt(E_PH*c.brightness)*10**(-c.gain_db/20)
    final_factor=10**(-c.output_excess_db/20)/np.sqrt(layout["fanin"])
    raw=np.zeros((c.calls,F),complex)
    for idx in pi:
        # Use every modeled bus, including its leakage at other carriers. The
        # omitted distant groups in a stratified panel are flagged in the record.
        raw+=actual[:,idx,op.nid]*final[idx,op.nid][None,:]
    raw*=final_factor/norm[None,:]
    y=raw[:,selected]/natural_field
    target=ideal[:,selected]
    error=y-target
    target_energy=float(powers(target).sum())
    field_error=float(np.linalg.norm(error)/np.sqrt(max(target_energy,1e-18)))
    gains_db=np.log10(np.maximum(1e-15,powers(y)/np.maximum(powers(target),1e-18)))*10
    fraction=len(selection)/(F/c.rows)
    # Each sampled output rail/group set is an unbiased area-energy projection
    # only for statistically representative matrices. Save the actual energies too.
    supplied=(cold/c.reads+(1-1/c.reads)*hot.mean())*RAILS/fraction*1000/(RAILS*WIDTH)**2
    realfit=np.vdot(target,y)/max(target_energy,1e-18)
    res=dict(config=asdict(c), native_selected=selected.tolist(), observed_guide_traversals=int(c.depth*len(pi)*c.calls),
             total_physical_mvm_section_sites=RAILS**2*F, finite_pump_guided_fj_mac=energy*RAILS/fraction*1000/(RAILS*WIDTH)**2,
             supplied_weight_fj_mac=float(supplied), loaded_recovered_fraction_lost_vs_free=depleted/max(residual_powers,1e-18),
             largest_abs_section_depletion_fraction=max_pump_change, peak_guided_weight_W=peak,
             loaded_pump_complex_change_rms=float(np.sqrt(spectral_spread/max(residual_powers,1e-18))),
             desired_share_incremental_idler_energy=inband_energy/max(total_gen,1e-25),
             output_relative_field_rms=field_error, min_vector_gain_db=float(gains_db.min()), mean_vector_gain_db=float(gains_db.mean()),
             output_residual_after_complex_scalar_fit=float(np.linalg.norm(y-realfit*target)/np.sqrt(max(target_energy,1e-18))),
             fitted_real_field_gain=float(realfit.real), null_first_probe_rms_relative_to_unit=float(np.sqrt(np.mean(abs(error[0])**2))),
             output_field_gain_db=float(20*np.log10(np.abs(realfit))),
             elapsed_seconds=time.monotonic()-tic)
    if return_arrays:return res,raw/natural_field,ideal
    return res
