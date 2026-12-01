"""Parallel, full-width circular SFG branch groups with one native comb output.

Each branch receives all N input teeth and computes a consecutive group of
Fourier masks. The K branches retain all raw idlers until a phase-registered
spatial sum, then share one optical fold and one native output amplifier.
"""
from functools import lru_cache
from math import ceil, isfinite, sqrt

import numpy as np

from recirculating_circular import DATA_HOP_DB, IDLER_HOP_DB, PUMP_PERIODS, _inverses


@lru_cache(maxsize=1024)
def _group_inverse_sum(length):
    return float(np.sum(_inverses(length)))


def _layout(n, branches):
    if type(n) is not int or n < 2 or type(branches) is not int or not 1 <= branches <= n:
        raise ValueError("Require integer width N >= 2 and 1 <= branches <= N.")
    return divmod(n, branches)


def power_denominator(n, branches):
    """Absolute preamp power transfer is slope * delivered pump pJ / denominator.

    A spatial 1:K splitter and a K:1 combiner together give 1/K in
    amplitude. The temporal guard and final fold cost the predecessor's
    additional factor of eight in energy. Sum |p_m|² = ||W||_F²/N = 1
    for unit row norms. Averaging over cyclic starts bounds the minimum
    pre-emphasis by the mean inverse transmission of the local slots.
    Equal-energy masks attain the bound, e.g. every row reads column zero.
    """
    short, extra = _layout(n, branches)
    total_inverse = (branches-extra) * _group_inverse_sum(short)
    if extra:
        total_inverse += extra * _group_inverse_sum(short+1)
    return 2 * 2 * PUMP_PERIODS * branches**2 * total_inverse / n


def best_branches(n):
    """Minimize worst-unit-row electrical pump at any fixed output gain."""
    _layout(n, 1)
    return min(range(1, n+1), key=lambda k: power_denominator(n, k))


def program(weights, branches):
    """Return (last Fourier mask index, chronological pump matrix) per guide.

    Pumps include local hop pre-emphasis. A common scalar controls the total
    delivered pump energy across all branches; spatial split/fold factors
    apply to the data path and have not been put into these pump arrays.
    """
    weights = np.asarray(weights)
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("Expected a square weight matrix.")
    n = len(weights)
    short, extra = _layout(n, branches)
    lengths = [short+1] * extra + [short] * (branches-extra)
    modes = np.arange(n)
    diagonals = weights[(modes[:, None] + modes) % n, modes]
    ramps = np.exp((2j*np.pi/n) * np.outer(modes, modes))
    pumps = np.fft.ifft(diagonals, axis=1).T * ramps
    mask_energies = np.sum(abs(pumps)**2, axis=1)
    inverse = np.concatenate([_inverses(length) for length in lengths])
    start = int(np.argmin([mask_energies[(modes+t) % n] @ inverse for t in modes]))
    chronological = (start + modes) % n
    pumps = pumps[chronological] * np.sqrt(inverse[:, None])
    groups = []
    offset = 0
    for length in lengths:
        last = offset + length
        groups.append((int(chronological[last-1]), pumps[offset:last]))
        offset = last
    return groups


def transfer(weights, branches=None):
    """Basis transfer at calibrated field scale, using the physical 2N-1 bins."""
    n = len(weights)
    if branches is None:
        branches = best_branches(n)
    groups = program(weights, branches)
    bins = np.arange(2*n-1)
    addresses = bins[:, None] - np.arange(n)
    valid = (addresses >= 0) & (addresses < n)
    addresses = np.clip(addresses, 0, n-1)
    phase = np.exp(2j*np.pi*bins/n)
    idler_hop = 10.**(-IDLER_HOP_DB/20.) * phase[:, None]
    data_hop = 10.**(-DATA_HOP_DB/20.)
    combined = np.zeros((len(bins), n), complex)
    for end, pumps in groups:
        idler = np.zeros_like(combined)
        data_amplitude = 1 / sqrt(2 * branches)  # time replication and spatial split
        for step, pump in enumerate(pumps):
            if step:
                data_amplitude *= data_hop
                idler *= idler_hop
            idler += data_amplitude * valid * pump[addresses]
        # For a local slot m, later hops leave phase^(end-m). The
        # branch registration therefore leaves phase^(-m) on its output.
        combined += idler * (phase**(-end))[:, None] / sqrt(branches)
    folded = combined[:n].copy()
    folded[:-1] += combined[n:]
    folded /= sqrt(2)  # symmetric two-band fold, last tooth paired with vacuum
    # Apply the common calibrated scale only after the physical split/sum.
    # The absolute energy calculation retains its squared magnitude.
    return folded * (2 * branches)


def operating_point(n, branches=None, pitch_ghz=25.):
    """Full-width parts, rate, and worst-case weak transfer for one MVM."""
    if not isfinite(pitch_ghz) or pitch_ghz <= 0:
        raise ValueError("Native pitch in GHz must be finite and positive.")
    if branches is None:
        branches = best_branches(n)
    short, extra = _layout(n, branches)
    longest = short + int(extra > 0)
    slot_ps = 1000. * PUMP_PERIODS / pitch_ghz + 160.
    visit_ps = max(320., slot_ps)
    frame_ps = longest * visit_ps
    replicas = ceil(frame_ps / 1000.)
    return dict(
        width=n, branches=branches, guide_visits=n, max_visits_per_guide=longest,
        branch_lengths=[short+1]*extra + [short]*(branches-extra),
        guides_per_core=branches, useful_real_macs_per_visit=n,
        unique_pump_teeth=n, simultaneous_independent_pump_combs=branches,
        simultaneous_guide_pump_tooth_pairs=branches*n, fresh_complex_pump_coefficients=n*n,
        raw_idler_teeth_per_branch=2*n-1,
        shared_final_folds=1, shared_final_amplifiers=1, signal_receivers=0,
        spatial_input_splitter_couplers=branches-1, spatial_output_combiner_couplers=branches-1,
        registered_raw_idler_paths=branches, temporal_input_guard_splitters=1,
        extra_exit_delays_for_short_branches=(branches-extra if extra else 0),
        extra_exit_delay_ps=(visit_ps if extra else 0.),
        native_carrier_translation_required=True, folding_shift_ghz=n*pitch_ghz,
        power_denominator=power_denominator(n, branches), link_gain_verified=False,
        single_packet_core_frame_ps=frame_ps, single_packet_core_rate_gvec_s=1000./frame_ps,
        useful_gmac_s_per_guide_single_packet=(n**2 * 1000. / (branches*frame_ps)),
        min_guides_at_1gvec_s_visit_occupancy=max(branches, ceil(n*slot_ps/1000.)),
        installed_guides_at_1gvec_s_whole_core_replication=branches*replicas,
        scope="Independent pump programming on a shared frequency grid, flat conversion, "
              "0.4 dB data and 0.5 dB idler loss per hop. Ideal launch, extra exit delays, "
              "phase registration, spatial couplers, fold and carrier translation apart "
              "from their stated power factors. Port gain under load and added routing, "
              "switching, path-locking, pump shaping, and amplifier electrical costs "
              "must be assessed separately.",
    )
