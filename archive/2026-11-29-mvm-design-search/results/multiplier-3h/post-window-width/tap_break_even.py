"""Price a phase-matched, amplified bypass around a single work-guide encounter.

All averages use per-MVM, per-real-MAC units from the loaded width-64 records.
Common-path loss is after the recombiner; the amplifier is in the bypass alone.
Run this script with Python and redirect its JSON output to tap_break_even.json.
"""

import json
from math import floor, log10, sqrt
from pathlib import Path

from project_resident_pump_reads import project


HERE = Path(__file__).resolve().parent
TAP = 0.25
SOURCE_EFFICIENCY = 0.25
AMP_EFFICIENCY = 0.20
VECTORS = 1000
PUMP_PHOTON_FJ = 6.62607015e-34 * 299792458 / 860e-9 * 1e15


def mean_cost(cold, refill, vectors):
    return refill + (cold - refill) / vectors


def bypass_gain(loss_db, work_power_recovery, tap=TAP):
    # Make sqrt(common) * [(1-tap)*sqrt(G) + tap*sqrt(recovery)] = 1.
    return ((10 ** (loss_db / 20) - tap * sqrt(work_power_recovery)) / (1 - tap)) ** 2


def tapped_cost(cold_wall, loss_db, work_power_recovery, vectors, tap=TAP):
    guide_optical = cold_wall * SOURCE_EFFICIENCY
    stored_optical = guide_optical / tap
    gain = bypass_gain(loss_db, work_power_recovery, tap)
    refill = stored_optical * (1 - tap) * max(0.0, gain - 1) / AMP_EFFICIENCY
    seed = stored_optical / SOURCE_EFFICIENCY
    # A reset is a cold seed. Gain is paid on each useful return, excluding
    # the final packet before a discard/reset.
    return mean_cost(seed, refill, vectors), refill


def max_common_loss(cold_wall, work_power_recovery, allowed_wall, vectors):
    """Largest loss in dB that meets the pump energy allowance; None if impossible."""
    stored_optical = cold_wall * SOURCE_EFFICIENCY / TAP
    allowed_refill = (vectors * allowed_wall - cold_wall / TAP) / (vectors - 1)
    if allowed_refill < 0:
        return None
    max_gain = 1 + allowed_refill * AMP_EFFICIENCY / ((1 - TAP) * stored_optical)
    max_loss = 20 * log10((1 - TAP) * sqrt(max_gain) + TAP * sqrt(work_power_recovery))
    return max_loss if max_loss >= 0 else None


def min_recovery(cold_wall, loss_db, allowed_wall, vectors):
    stored_optical = cold_wall * SOURCE_EFFICIENCY / TAP
    allowed_refill = (vectors * allowed_wall - cold_wall / TAP) / (vectors - 1)
    if allowed_refill < 0:
        return None
    max_gain = 1 + allowed_refill * AMP_EFFICIENCY / ((1 - TAP) * stored_optical)
    return (max(0, 10 ** (loss_db / 20) - (1 - TAP) * sqrt(max_gain)) / TAP) ** 2


def ase_example(cold_wall, slots, retained_modes, loss_db):
    # Ideal additive noise only: a fully phase-insensitive quantum-limited
    # bypass amplifier adds G-1 photons per retained mode in normal ordering.
    # All modes have unit round-trip amplitude response, uncorrelated increments.
    gain = bypass_gain(loss_db, 1.0)
    added_per_mode = 10 ** (-loss_db / 10) * (1 - TAP) * (gain - 1)
    stored = cold_wall * 4096 * SOURCE_EFFICIENCY / TAP / (PUMP_PHOTON_FJ * slots)
    variance_increment = added_per_mode * retained_modes / stored
    return dict(average_stored_photons_per_slot=stored, retained_modes=retained_modes,
                added_photons_per_mode_per_return=added_per_mode,
                pump_rms_after_1000_returns=sqrt(1000 * variance_increment),
                max_returns_at_five_percent_pump_rms=floor(.05**2 / variance_increment))


def analyze(seed):
    prefix = f"n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed{seed}-sat30pj"
    single = project(HERE / (prefix + "-dfg1.json"), VECTORS)
    five = project(HERE / (prefix + "-dfg5-eta0.756.json"), VECTORS)
    result = []
    for one, five_stage in zip(single["stages"], five["stages"]):
        other = mean_cost(one["sfg_cold"], one["sfg_refill"], VECTORS) + one["sample_amplifier_mean"]
        old_dfg = mean_cost(one["dfg_cold"], one["dfg_refill"], VECTORS)
        five_budget_for_dfg = five_stage["projected_total_mean"] - other
        five_weight_mean = mean_cost(five_stage["sfg_cold"], five_stage["sfg_refill"], VECTORS)
        five_other = five_stage["projected_total_mean"] - five_weight_mean
        five_budget_for_both = five_stage["projected_total_mean"] - one["sample_amplifier_mean"]
        scenarios = []
        for loss_db in (0.8, 0.1, 0.05, 0.02, 0.0):
            for recovery in (1.0, 0.90):
                new_dfg, refill = tapped_cost(one["dfg_cold"], loss_db, recovery, VECTORS)
                tapped_weight, _ = tapped_cost(one["sfg_cold"], loss_db, recovery, VECTORS)
                five_weight, _ = tapped_cost(five_stage["sfg_cold"], loss_db, recovery, VECTORS)
                # An ideally impedance-matched coherent refill can recycle the
                # same pure work field, if the residual shape and phase are known.
                ideal_refill = one["dfg_cold"] * (1 - 10 ** (-loss_db / 10) * recovery)
                matched_passive = mean_cost(one["dfg_cold"], ideal_refill, VECTORS)
                period_beating_fresh = None
                if refill < one["dfg_cold"]:
                    period_beating_fresh = floor((one["dfg_cold"] / TAP - refill) /
                                                 (one["dfg_cold"] - refill)) + 1
                scenarios.append(dict(common_loss_db=loss_db, work_power_recovery=recovery,
                                      active_readout_only_total=other + new_dfg, dfg_mean=new_dfg,
                                      dfg_steady_refill=refill, dfg_full_seed=one["dfg_cold"] / TAP,
                                      active_weight_and_readout_total=tapped_weight + new_dfg +
                                          one["sample_amplifier_mean"],
                                      active_weights_in_five_pass_total=five_other + five_weight,
                                      matched_loss_ideal_one_pass_passive_dfg=matched_passive,
                                      minimum_reads_to_beat_fresh_dfg_each_vector=period_beating_fresh))
        result.append(dict(baseline_single_pass=one["projected_total_mean"],
                           baseline_five_pass=five_stage["projected_total_mean"],
                           single_pass_without_dfg=other, single_pass_dfg_cold=one["dfg_cold"],
                           single_pass_dfg_steady_refill=one["dfg_refill"],
                           remaining_dfg_budget_vs_five_pass=five_budget_for_dfg,
                           loss_ceiling_db_vs_incumbent_one_at_unity_recovery=
                               max_common_loss(one["dfg_cold"], 1, old_dfg, VECTORS),
                           loss_ceiling_db_vs_incumbent_five_at_unity_recovery=
                               max_common_loss(one["dfg_cold"], 1, five_budget_for_dfg, VECTORS),
                           loss_ceiling_db_for_active_weights_only_in_five_at_unity_recovery=
                               max_common_loss(five_stage["sfg_cold"], 1, five_weight_mean, VECTORS),
                           active_weight_loss_ceiling_db_by_matched_residency={
                               reads: max_common_loss(
                                   five_stage["sfg_cold"], 1,
                                   mean_cost(five_stage["sfg_cold"], five_stage["sfg_refill"], reads),
                                   reads)
                               for reads in (17, 64, 104, 1000)
                           },
                           loss_ceiling_db_for_both_active_single_pass_vs_stock_five_at_unity_recovery=
                               max_common_loss(one["dfg_cold"] + one["sfg_cold"], 1,
                                               five_budget_for_both, VECTORS),
                           min_work_power_recovery_vs_five_at_lossless_common=
                               min_recovery(one["dfg_cold"], 0, five_budget_for_dfg, VECTORS),
                           unity_recovery_ase_sfg=ase_example(one["sfg_cold"], 64, 127, .8),
                           unity_recovery_ase_dfg=ase_example(one["dfg_cold"], 1, 1, .8),
                           scenarios=scenarios))
    return dict(seed=seed, samples=[single["sample"], five["sample"]], stages=result)


if __name__ == "__main__":
    print(json.dumps(dict(
        purpose="Analytic electrical-energy screen; excludes signal-dependent mode dynamics, "
                "amplifier standby, controller/locking energy and external Fourier-mask programming.",
        assumptions=dict(tap_power=TAP, seed_wall_efficiency=SOURCE_EFFICIENCY,
                         bypass_amp_wall_efficiency=AMP_EFFICIENCY, reads_per_seed=VECTORS,
                         common_loss="after the recombiner; pass-specific work recovery specified separately",
                         benchmark="Same W held for 1,000 vectors; baseline pump amortization exact in its "
                                   "model; signal amplifier is the corresponding 17-vector stage mean. "
                                   "Both comparison circuits retain their archived 0.8 dB inter-vector loss. "
                                   "New loop evaluated at matched guide-facing mean pump field and scaling.",
                         noise="Illustration of undamped per-mode ASE diffusion only from a quantum-limited "
                               "linear phase-insensitive amplifier; excludes phase lock, depletion, mode "
                               "distortion, and amplitude servo. RMS pump error is not MVM field error."),
        units="fJ of wall energy per useful real MAC unless explicitly specified",
        cases=[analyze(seed) for seed in (101, 159)]), indent=2, allow_nan=False))
