"""Power and noise screens for the archived fixed-reference two-DFG encoders.

Four tiled 64-square matrices implement the native 128-square map. The joint
frequency/time decoder uses the rank-one Fourier slot directions. Other codes
use a physical temporal collector. This is a weak-field feasibility screen.
"""
from functools import lru_cache
from math import ceil, log10, sqrt

import numpy as np

from bundled_optics import compilers
from optimization_workload import dense_case
from sfg_system import N, SIGNAL_PHOTON_FJ


WIDTH = 64
PACKET_PS = 20.
SLOTS = 64


def propose(rng, parent=None):
    axes = dict(code=["Fourier ramp", "cyclic sparse source", "cyclic flat mask", "binary flat mask"],
                collector=["joint sorter", "equal sum", "clocked capture", "binary 128-tap", "mixed radix"],
                weight_mw=[4., 12., 30., 50., 80.], reference_mw=[8., 20., 50., 80.],
                dfg_per_w=[.05, 2.], port_pj=[.5, 1., 2., 4.], loop_db=[.1,.2,.5])
    c = {} if parent is None else dict(parent)
    for key in (axes if not c else [str(rng.choice(list(axes)))]):
        c[key] = rng.choice(axes[key]).item()
    if c["collector"] == "joint sorter":
        c["code"] = "Fourier ramp"
    return c


@lru_cache(maxsize=20)
def program(seed, code):
    ref = compilers()[0]
    w, _ = dense_case(seed, 0)
    n = WIDTH
    h4 = np.ones((4,4))-2*np.eye(4)
    binary = (1+np.kron(np.kron(h4,h4),h4))/(2*sqrt(2*n-1))
    norms = []
    worst_reconstruction = 0.
    for i in (0,n):
        for j in (0,n):
            target = w[i:i+n,j:j+n]
            if code == "Fourier ramp":
                refs, weights = ref.phase_ramp_encoding(target)
            elif code == "binary flat mask":
                refs = binary[:,np.arange(2*n-1)%n]
                weights = ref.periodic_weights(target,binary)
            elif code in ("cyclic sparse source","cyclic flat mask"):
                refs, weights = ref.cyclic_pairs(target, flat_source=code=="cyclic flat mask")
            else:
                raise ValueError(code)
            terms = ref.slot_matrices(refs,weights)
            error = np.linalg.norm(terms.sum(axis=0)-target)/np.linalg.norm(target)
            if error > 1e-10:
                raise ArithmeticError("Archived code failed arbitrary-target basis reconstruction")
            if code == "Fourier ramp":
                u = np.fft.fft(np.eye(n))/sqrt(n)
                accepted = np.einsum("km,mkj->mj",u.conj(),terms)
                np.testing.assert_allclose(terms,u.T[:,:,None]*accepted[:,None,:],atol=1e-11)
            norms.extend(np.linalg.norm(weights,axis=1))
            worst_reconstruction = max(worst_reconstruction,float(error))
    return np.array(norms),worst_reconstruction


def evaluate(c,seed):
    norms,error = program(seed,c["code"])
    n = WIDTH
    # Hardware has the same worst-slot source cap across all four blocks.
    k = 1/max(norms)
    weights_w, ref_w = c["weight_mw"]/1000, c["reference_mw"]/1000
    collector = c["collector"]
    # Collect n orthogonal Fourier outputs losslessly in principle, or pay the
    # 1/n normalized sum of independent temporal modes. Include excess loss.
    if collector == "joint sorter":
        if c["code"] != "Fourier ramp":
            raise ValueError("Joint sorter needs orthogonal known slot directions")
        projection = 1.
        collector_loss_db = 1.
    elif collector == "clocked capture":
        transmission = 10**(-c["loop_db"]/10)
        projection = 1/sum(transmission**(-np.arange(n)))
        collector_loss_db = 1.5
    elif collector in ("binary 128-tap","mixed radix"):
        # A coherent read of n output slots from the archive's 1/128 FIR.
        projection = n/128**2
        collector_loss_db = 14*.20 if collector=="binary 128-tap" else 4*.64+2*.50
    else:
        projection = 1/n
        collector_loss_db = .2*6
    # Two-way data split across row blocks, n temporal copies, and a normalized
    # two-column final sum cost 1/(4*n) in power for one common input packet.
    pass_gain = c["dfg_per_w"]**2*weights_w*ref_w*k**2
    gain = pass_gain*projection/(4*n)*10**(-(4.5+collector_loss_db)/10)
    restore = max(1.,1/gain)
    photons = c["port_pj"]*1000/(N*SIGNAL_PHOTON_FJ)
    noise_photons = 1.58*(restore-1)
    noise_floor = sqrt((1+2*noise_photons)/(4*photons))
    # The fixed flat mask discards light, already represented in refs. Charge
    # the entire pre-mask reference; dedicated cyclic light is normalized too.
    rails = dict(weight=weights_w*PACKET_PS*sum((k*norms)**2)/.25,
                 reference=ref_w*PACKET_PS*len(norms)/.4, input=c["port_pj"]/.4,
                 amplifier=(c["port_pj"]*(1-gain)+noise_photons*N*SIGNAL_PHOTON_FJ/1000)/.121)
    return dict(architecture="Two DFG guides per tile with a fixed reference code",
                regime=c["code"]+", "+collector, universal=True, feasible=True,
                boundary="weak two-DFG source and restoration lower bound", precision_basis="lower_bound",
                guides=8, visits=512, matrix_count=1, rate_gvec_s=1/(64*.286),
                energy_fj_mac=sum(rails.values())*1000/(.95*N*N), rms=noise_floor, rails_pj=rails,
                parts={"nonlinear_guides":8,"weight_comb_ports":4,"reference_comb_ports":4,
                       "input_temporal_splitters":4,"temporal_or_joint_decoders":4,
                       "output_column_combiner":2,"output_amplifiers_min_20db":ceil(-log10(gain)/2)},
                teeth=127, pump_pitch_ghz=50.,pump_span_thz=6.3,packet_ps=PACKET_PS,
                ideal_reconstruction_error=error,restore_gain_db=-10*log10(gain),
                collector_projection=projection, independent_mac_per_transit=32,
                notes="Four parallel 64-square tiles; conservative nonoverlapped 286 ps visit spacing. "
                      "Archive compiler on an independently specified dense W. Final-amplifier noise only. "
                      "Assumed 1 dB for a hypothetical joint sorter, 4.5 dB other path loss. "
                      "Omits extra noise, interstage depletion, locks and raw-to-compiled programming.")
