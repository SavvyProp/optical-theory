"""Local homodyne of full Hankel bands with frame-addressed signed charge storage."""
from math import sqrt

import numpy as np


def receiver_parts(parts,n,strips,fanout,groups,final_ps,frame_ps,size=128):
    channels = n*strips*len(fanout)
    # Each frame retains all row accumulators from its first partial until
    # emission. This conservative dedicated allocation avoids sharing cells.
    holds = size*(1+int(np.floor(final_ps/frame_ps)))
    parts.update(balanced_receivers=channels, matched_receiver_demux_banks=strips*len(fanout),
                 electronic_current_routers=channels, partial_samples_per_vector=size*groups,
                 held_samples=holds, extra_hold_selectors=holds-size,
                 registered_partial_paths=0, fixed_partial_deskew_delays=0,
                 time_demux_binary_switches=0, output_accumulator_couplers=0,
                 local_lo_delay_selections=strips*sum(fanout.values()))


def variance(groups,d):
    reset = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2
    return reset+groups*d.receiver_electrons_rms**2


def observe(z,d,b,rng,phase,metrics):
    groups = metrics["charge_groups"]
    reference = b.reference
    signal_sum = np.sqrt(b.signal)*z*np.exp(-1j*np.deg2rad(phase))
    signal_energy = b.signal*metrics["partial_power"]
    mean = (groups*reference+signal_energy)/2
    beat = np.sqrt(reference)*signal_sum.real
    # Imbalanced signal quadratures in separate observations contribute shot
    # noise even when the signed difference charges sum to zero.
    if np.min(mean-abs(beat)) < -1e-8:
        raise ArithmeticError("Inconsistent per-partial photon statistics")
    shape = (48,*z.shape)
    delta = rng.poisson(np.maximum(0,mean+beat),shape)-rng.poisson(np.maximum(0,mean-beat),shape)
    return (delta+rng.normal(0,sqrt(variance(groups,d)),shape))/(2*np.sqrt(reference*b.signal))


def propose(rng,parent=None):
    from search_circulant import propose as physical
    cfg = physical(rng,parent)
    cfg.update(cyclic=False,charge=True)
    return cfg
