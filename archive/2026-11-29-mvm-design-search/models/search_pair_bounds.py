"""Archive-based pump, signal restoration and quantum-noise screens for Hankel pair sums."""
from functools import lru_cache
from math import ceil, log10, log2, sqrt

import numpy as np

from hankel_displacement_pairs import compile_pairs
from bundled_optics import compilers
from sfg_system import N, SIGNAL_PHOTON_FJ


def column_pairs(w):
    """Archive fixed_pair_program extended to other even comb widths."""
    n = len(w)
    ij = np.add.outer(np.arange(n), np.arange(n))
    dw = w[1:, 1:] - w[:-1, :-1]
    pairs = []
    remainder = w.copy()
    for k in range(n//2):
        a, b = np.zeros((2, 2*n-1))
        b[k], a[:n-1] = 1., -dw[:, k]
        j = n//2+k
        if j < n-1:
            b[n+j], a[n:] = 1., dw[:, j]
        remainder -= a[ij] @ b[ij]
        pairs.append((a, b))
    taps = np.r_[remainder[0, ::-1], remainder[1:, 0]]
    reversal = np.zeros(2*n-1)
    reversal[n-1] = 1.
    pairs.append((taps, reversal))
    return pairs


@lru_cache(maxsize=32)
def compiled(seed, compiler):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(N, N)))
    w = q * np.sign(np.diag(r))
    ij = np.add.outer(np.arange(N), np.arange(N))
    if compiler == "archived Vandermonde":
        archived = compilers()[1].compile_hankel_pairs(w, seed=1)[0]
        pairs = [(np.r_[a[0],a[1:,-1]], np.r_[b[0],b[1:,-1]]) for a,b in archived]
    else:
        pairs = compile_pairs(w)[0] if compiler == "displacement SVD" else column_pairs(w)
    factors = [(a[ij], b[ij]) for a, b in pairs]
    assembled = sum(a@b for a, b in factors)
    np.testing.assert_allclose(assembled, w, atol=1e-10)
    c = np.array([np.linalg.norm(a)*np.linalg.norm(b) for a, b in pairs])
    first = np.array([np.linalg.norm(b[ij])**2 / (N*np.vdot(b, b).real) for _, b in pairs])
    return c, first


def propose(rng, parent=None):
    axes = dict(compiler=["displacement SVD", "fixed-column", "archived Vandermonde"],
                material=["DFG", "FWM"], collector=["binary delay lattice", "programmable taps"],
                supply=["direct shaped light", "tapped weight memory"],
                peak_mw=[12., 20., 33.33, 50., 75., 100.],
                reference_mw=[20., 33.33, 50., 75.],
                middle_gain_db=[0., 6., 10., 15., 20.], port_pj=[.5, 1., 2., 4.])
    config = {} if parent is None else dict(parent)
    keys = list(axes) if not config else [str(rng.choice(list(axes)))]
    for key in keys:
        config[key] = rng.choice(axes[key]).item()
    if config["material"] == "DFG":
        config["reference_mw"] = 0.
    elif config["reference_mw"] == 0:
        config["reference_mw"] = 50.
    return config


def evaluate(config, seed):
    c, first = compiled(seed, config["compiler"])
    k, peak = len(c), config["peak_mw"]/1000
    period_ps = 20.
    levels = ceil(log2(k))
    if config["collector"] == "binary delay lattice":
        slots = 2**levels
        share = np.full(k, 1/slots)
        relative_power = c / max(c)
        denominator = slots * max(c)
        # Padded dark slots still occupy the delay grid. Only lit pump pulses
        # are costed. Assume the two optical lattice paths each lose 0.2 dB per level.
        time_ps, optical_stages = 2*slots*25., 2*levels
    else:
        slots = k
        share = c / sum(c)
        relative_power = np.ones(k)
        denominator = sum(c)
        # Two independently adjustable branch trees. Target-dependent powers
        # set input and output coupler angles; no electrical control discount.
        time_ps, optical_stages = 2*slots*25., 2*(slots-1)
    ratio = 2.*peak if config["material"] == "DFG" else .468*peak*(config["reference_mw"]/1000)/.05**2
    # Normalized weak single-factor amplitude is sqrt(ratio) at peak pump.
    # Both weights are driven at fraction c_i/max(c) in the equal-split case.
    # Each field factor then gets sqrt(fraction).
    leg = 10**(-.2 * levels/10)
    middle = 10**(config["middle_gain_db"]/10)
    band_path = 10**(-.5/10)
    first_light_pj = config["port_pj"] * leg * ratio * band_path * np.dot(share*relative_power, first)
    power_gain = (ratio / denominator)**2 * leg**2 * band_path**2 * middle
    restore = max(1., 1/power_gain)
    photons_per_tooth = config["port_pj"]*1000/(N*SIGNAL_PHOTON_FJ)
    final_ase = 1.58*(restore-1)
    rms_floor = sqrt((1+2*final_ase)/(4*photons_per_tooth))
    supply_eff = .25 if config["supply"] == "direct shaped light" else .095
    pump_pj = 2*peak*period_ps*sum(relative_power)/supply_eff
    ref_pj = 2*k*config["reference_mw"]*.024/.40
    # Lower bound on aggregate amplifier electric work: coherent signal light
    # added between layers and at the native output; finally emitted ASE costs
    # optical energy too. Unmeasured bias, control and internal modes can add cost.
    amp_pj = (first_light_pj*(middle-1) + config["port_pj"]*max(0., 1-power_gain)
              + final_ase*N*SIGNAL_PHOTON_FJ/1000)/.121
    data_pj = config["port_pj"]/.40
    fj = (pump_pj+ref_pj+amp_pj+data_pj)*1000/(.95*N*N)
    gain_db = 10*log10(restore)
    return dict(architecture=config["material"]+" full-output sum of two-Hankel products",
                regime=config["supply"]+", "+config["collector"], universal=True,
                boundary="optical restoration and pump lower bound", rate_gvec_s=1000/time_ps,
                energy_fj_mac=float(fj), rms=rms_floor, guides=2,
                parts={"nonlinear_guides":2, "pump_injection_ports":2,
                       "temporal_split_and_combine_elements":optical_stages, "output_amplifiers_min_20db":ceil(gain_db/20),
                       "mid_amplifiers":int(middle>1), "phase_reference_pump_ports":2*int(config["material"]=="FWM")},
                feasible=True, precision_basis="lower_bound", visits=2*k, matrix_count=1, teeth=255,
                input_pitch_ghz=50., output_pitch_ghz=50., pump_pitch_ghz=50., pump_span_thz=12.7,
                packet_ps=20., tap_norm_cost=float(sum(c)), restore_gain_db=gain_db,
                pump_floor_fj_mac=(pump_pj+ref_pj)*1000/(.95*N*N), compiled_slots=k,
                notes="Pair sum verified on a supplied dense orthogonal W. Flat weak interaction; "
                      "includes final ASE floor, excludes earlier amplifier/conjugator noise, depletion, "
                      "locks, gate electronics, weight compilation, input encoding and saturation. "
                      "Throughput is a conservative nonoverlapped frame schedule.")
