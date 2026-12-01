"""Compare full-width optical MVMs at equal workload, brightness, rate and spectrum.

The two 25 GHz SFG cases share the same weak-conversion model. A balanced-factor
FWM control scales the archived fixed pump-product example to the same native
packet. Its ideal factors have a different evidence scope. All electrical
figures here cover only pump sources and replacement of coherent signal light.
"""
import argparse
import json
from math import ceil, floor, isfinite, log10, log2, sqrt

import numpy as np

from grouped_circular import best_branches, power_denominator, program
from recirculating_circular import (DATA_HOP_DB, IDLER_HOP_DB, PUMP_PERIODS,
                                    PUMP_WALL_EFFICIENCY, SLOPE_PER_PJ)
from repeated_hankel_screen import ETA, REFERENCE_PS, SLOT_PS, SOA, _depth, _fit_supplied
from ttt_pump_workload import add_workload_arguments, workload_options, workload_panel

PHOTONS_PER_UNIT = 60_000
PHOTON_PJ = 6.62607015e-34 * 299792458 / 1.54e-6 * 1.e12
FIELD_RMS = .10
GAIN_DB = 20.
NOISE_LIMITED_GAIN = 1 + 2 * PHOTONS_PER_UNIT * FIELD_RMS**2
FWM_NF = 10**.5  # The archived 5 dB signal-amplifier noise factor.


def _sfg_rails(n, denominator, slope_multiple, amp_db):
    if not isfinite(amp_db) or not isfinite(slope_multiple) or amp_db < 0 or slope_multiple <= 0:
        raise ValueError("Use a positive finite conversion multiple and a nonnegative amplifier limit.")
    pump_pj_at_unity = denominator / (SLOPE_PER_PJ * slope_multiple * PUMP_WALL_EFFICIENCY)
    amp_pj_at_large_gain = n * PHOTONS_PER_UNIT * PHOTON_PJ / SOA
    gain_limit = 10**(min(amp_db, 10*log10(NOISE_LIMITED_GAIN))/10)
    # At native unity the two electrical rails sum to C + (A-C)/G. At fixed
    # brightness this is monotone on the interval allowed by noise and gain.
    gain = gain_limit if pump_pj_at_unity > amp_pj_at_large_gain else 1.
    pump_pj = pump_pj_at_unity / gain
    amp_pj = amp_pj_at_large_gain * (1 - 1/gain)
    total = pump_pj + amp_pj
    return dict(electrical_pj_vector=total, electrical_fj_mac=total*1000/n**2,
                pump_wall_pj=pump_pj, coherent_gain_wall_pj=amp_pj,
                delivered_pump_pj=pump_pj*PUMP_WALL_EFFICIENCY,
                gain_db=10*log10(gain), nominal_net_gain_db=0.,
                amplifier_only_field_rms=sqrt((gain-1)/(2*PHOTONS_PER_UNIT)))


def sfg_point(n, branches, slope_multiple, amp_db=GAIN_DB):
    """Optimistic cost at fixed native brightness for the compiler's worst unit-row program."""
    return _sfg_rails(n, power_denominator(n, branches), slope_multiple, amp_db)


def _resources(n, visits, guides, teeth, raw, pitch_ghz):
    slot_ps = max(320., 160. + PUMP_PERIODS * 1000. / pitch_ghz)
    frame_ps = ceil(visits/guides) * slot_ps
    replicas = ceil(frame_ps/1000)
    return dict(compute_guides_per_core=guides, total_guide_visits=visits,
                distinct_pump_teeth=teeth, concurrent_guide_pump_tooth_pairs=teeth*guides,
                pump_span_thz=(teeth-1)*pitch_ghz/1000,
                raw_idler_teeth_per_guide=raw, raw_idler_span_thz=(raw-1)*pitch_ghz/1000,
                useful_macs_per_guide_visit=n**2/visits,
                useful_macs_per_programmed_tooth_visit=n**2/(visits*teeth),
                simple_core_rate_gvec_s=1000/frame_ps, installed_guides_at_1gvec_s=guides*replicas,
                useful_gmac_s_per_installed_guide_at_1gvec_s=n**2/(guides*replicas))


def _fwm_controls(pitch_ghz):
    # Keep the reference x weight product (50 mW)^2 fixed at its archive anchor.
    # Minimize P_ref*t_ref+P_w*t_w at equal net source efficiencies.
    weight_ps = 1000/pitch_ghz
    reference_ps = weight_ps * REFERENCE_PS/SLOT_PS
    ref_mw = 50 * sqrt(weight_ps/reference_ps)
    weight_mw = 50**2/ref_mw
    wall_pj = (ref_mw*reference_ps + weight_mw*weight_ps) / (1000*PUMP_WALL_EFFICIENCY)
    return dict(reference_mw=ref_mw, total_weight_mw=weight_mw,
                programmed_packet_ps=weight_ps, reference_packet_ps=reference_ps,
                both_pump_rails_wall_pj_per_visit=wall_pj)


def _serial(n, pitch_ghz):
    visits = _depth(n)
    q = ETA*n/(2*n-1)
    q_return = q * 10**(-DATA_HOP_DB/10)
    incident = n*PHOTONS_PER_UNIT*PHOTON_PJ
    pump_pj = visits*_fwm_controls(pitch_ghz)["both_pump_rails_wall_pj_per_visit"]
    amp_pj = ((visits-1)*(1-q_return) + (1-q))*incident/SOA
    total = pump_pj+amp_pj
    # Same native brightness throughout, so the final restored circulating port
    # already is the external port. Apply the archived balanced per-visit noise.
    noise = sqrt(((visits-1)*(1+(FWM_NF/q_return-1)/2) + 1+(FWM_NF/q-1)/2)
                 / PHOTONS_PER_UNIT)
    return dict(electrical_pj_vector=total, electrical_fj_mac=1000*total/n**2,
                pump_wall_pj=pump_pj, coherent_gain_wall_pj=amp_pj,
                restoration_db_per_visit_with_return=-10*log10(q_return),
                restoration_db_final_visit=-10*log10(q), nominal_net_gain_db=0.,
                balanced_added_field_rms=noise,
                within_noise_allowance=noise <= FIELD_RMS,
                resources=_resources(n, visits, 1, 2*n-1, 3*n-2, pitch_ghz))


def _same_dense_input(seed, pitch_ghz):
    n = 8
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    weights = rng.normal(size=(2, n, n))
    weights /= np.linalg.norm(weights, axis=2, keepdims=True)
    panels = []
    for idx, target in enumerate(weights):
        taps, details = _fit_supplied(target, seed+idx)
        indices = np.add.outer(np.arange(n), np.arange(n))
        factors = taps[:, indices]
        gains = np.sum(taps**2, axis=1)/ETA
        gains[:-1] *= 10**(DATA_HOP_DB/10)
        prefix = np.eye(n)
        amp_pj = 0.
        for mat, gain in zip(factors, gains):
            prefix = mat @ prefix
            # Independent zero-mean unit-RMS coordinates give ||prefix||_F²
            # mean output energy in native units at this visit.
            amp_pj += max(0., 1-1/gain) * np.sum(prefix**2) * PHOTONS_PER_UNIT * PHOTON_PJ/SOA
        suffix = np.eye(n)
        noise_quanta = 0.
        for mat, gain in zip(factors[::-1], gains[::-1]):
            noise_quanta += max(0., (gain-1)/2) * np.sum(suffix**2)
            suffix = suffix @ mat
        pump_pj = len(taps)*_fwm_controls(pitch_ghz)["both_pump_rails_wall_pj_per_visit"]
        fwm_pj = pump_pj+amp_pj
        k = best_branches(n)
        masks = program(target, k)
        actual_denominator = 8*k*k*sum(float(np.sum(abs(pumps)**2)) for _, pumps in masks)
        panels.append(dict(fit_relative_error=details["relative_dense_fit_error"],
                           fwm_nominal_net_gain_db=0.,
                           fwm_within_available_gain=bool(max(gains) <= 10**(GAIN_DB/10)),
                           fwm_electrical_pj_vector=fwm_pj, fwm_electrical_fj_mac=1000*fwm_pj/n**2,
                           fwm_pump_wall_pj=pump_pj, fwm_coherent_gain_wall_pj=amp_pj,
                           fwm_gain_db_range=[float(10*log10(v)) for v in (min(gains), max(gains))],
                           fwm_amp_only_rms_floor=sqrt(noise_quanta/(n*PHOTONS_PER_UNIT)),
                           sfg_branches=k, sfg_at_actual_program={str(s): _sfg_rails(
                               n, actual_denominator, s, GAIN_DB) for s in (1,4)}))
    return dict(width=n, seed=seed, matrices=panels, source="Same row-normalized matrices and factor "
                "programs as the round's supplied-dense serial control. Mean signal energy uses isotropic "
                "unit-RMS inputs. The FWM estimate applies calibrated weak flat conversion to each fitted "
                "factor and propagates quantum-limited phase-insensitive amplifier noise through the "
                "remaining factors. It omits spontaneous conjugation noise, depletion, compression and bias.")


def _pareto(n, candidates, pitch_ghz):
    # Installed guides @ common rate and total electrical energy, retaining the
    # fewest per-core branches if the two metrics tie exactly.
    options = []
    for k in candidates:
        guides = _resources(n, n, k, n, 2*n-1, pitch_ghz)["installed_guides_at_1gvec_s"]
        options.append((guides, sfg_point(n,k,4)["electrical_fj_mac"], k))
    frontier = []
    lowest_cost = float("inf")
    for guides, cost, k in sorted(options):
        if cost < lowest_cost:
            frontier.append(dict(compute_guides_per_core=k, installed_guides_at_1gvec_s=guides,
                                 partial_fj_mac=cost))
            lowest_cost = cost
    return frontier


def _width(n, pitch_ghz):
    k = best_branches(n)
    stored = {str(s): sfg_point(n,1,s) for s in (1,4)}
    grouped = {str(s): sfg_point(n,k,s) for s in (1,4)}
    return dict(width=n, useful_dense_macs=n*n, energy_optimal_sfg_branches=k,
                sfg_stored=stored, sfg_grouped=grouped,
                sfg_grouped_resources=_resources(n,n,k,n,2*n-1,pitch_ghz),
                sfg_stored_resources=_resources(n,n,1,n,2*n-1,pitch_ghz),
                stored_over_grouped_partial_energy_4x=stored["4"]["electrical_pj_vector"]
                                                      /grouped["4"]["electrical_pj_vector"],
                extra_uniform_group_path_loss_to_erase_pump_advantage_db=10*log10(
                    power_denominator(n,1)/power_denominator(n,k)),
                installed_guide_energy_pareto_4x=_pareto(n,range(1,n+1),pitch_ghz),
                sfg_grouped_noise_limited_gain_4x=sfg_point(n,k,4,10*log10(NOISE_LIMITED_GAIN)),
                serial_fwm_balanced=_serial(n,pitch_ghz))


def _cap_summary(cap, pitch_ghz, span_thz, energy_rows):
    addresses = min(cap, 1+floor(span_thz*1000/pitch_ghz+1e-12))
    summaries = {}
    for family, max_n in (("stored_sfg",addresses),("grouped_sfg",addresses),
                          ("serial_fwm_balanced",(addresses+1)//2)):
        permitted = list(range(2,max_n+1))
        if not permitted:
            summaries[family] = dict(max_native_width=None, lowest_partial_fj_mac=None)
            continue
        eligible = [n for n in permitted if energy_rows[n][family][2]]
        if not eligible:
            summaries[family] = dict(max_native_width=max_n, lowest_partial_fj_mac=None)
            continue
        best_n = min(eligible, key=lambda n: energy_rows[n][family][0])
        fj, k, _ = energy_rows[best_n][family]
        max_fj, max_k, within_noise = energy_rows[max_n][family]
        summaries[family] = dict(max_native_width=max_n, widths_within_modeled_noise=len(eligible),
                                 best_width=best_n, best_branches=k, lowest_partial_fj_mac=fj,
                                 at_max_width_partial_fj_mac=max_fj, at_max_width_branches=max_k,
                                 at_max_width_within_modeled_noise=within_noise,
                                 best_electrical_pj_vector=fj*best_n**2/1000)
    common = (addresses+1)//2
    return dict(pump_tooth_cap=cap, common_max_native_width=common if common >= 2 else None,
                families=summaries)


def _normalized_scaling(max_width):
    if max_width < 2:
        return None
    # For equal branch lengths L the pump cost per MAC is set by L alone.
    # For a partition into unequal Lj, each group's weighted loss sum is at
    # least min_L(B_L/L²)*Lj³. Jensen gives K² sum(Lj³) >= N³, so an uneven
    # partition cannot beat the best equal-size branch in the admitted range.
    factor, length = min((power_denominator(n,1)/n**2, n) for n in range(2,max_width+1))
    # A length-one branch has no hops: denominator=8 for one branch.
    if 8 < factor:
        factor, length = 8., 1
    result = {"branch_length_search_max":max_width, "best_visits_per_branch":length,
              "minimum_power_denominator_per_dense_mac":factor}
    for name, gain in (("20db",10**(GAIN_DB/10)), ("noise_limited",NOISE_LIMITED_GAIN)):
        result[name+"_4x_pump_only_fj_mac"] = 1000*factor/(4*SLOPE_PER_PJ*PUMP_WALL_EFFICIENCY*gain)
    result["balanced_fwm_large_width_restoration_only_fj_mac"] = (
        1000*(1-ETA/2*10**(-DATA_HOP_DB/10))*PHOTONS_PER_UNIT*PHOTON_PJ/(2*SOA))
    result["analysis"] = (
        "For K equal branches of length L=N/K, the SFG power denominator divided by N² is "
        "8 B_L/L², where B_L is the mean over local positions of their inverse data/idler power "
        "transmission. Choosing more equal-length branches leaves this quantity unchanged. "
        "For unequal lengths the bound follows from K² sum(L_i³) >= N³. It applies to all "
        "admitted integer widths. The FWM balanced-control pump scales with factor visits, "
        "approximately N/2. Its circulating unit-brightness signal replacement scales as N "
        "times visits. The quoted large-width restoration asymptote alone assumes those "
        "balanced gains can continue indefinitely; balanced noise variance also grows with visits.")
    return result


def comparison(widths, caps=(64,128,256,516), pitch_ghz=25., span_thz=6.5, seed=261126,
               *, pump_workload=None):
    if not widths or any(type(n) is not int or n<2 for n in widths):
        raise ValueError("Choose one or more native integer widths of 2 or greater.")
    if not caps or any(type(c) is not int or c<1 for c in caps):
        raise ValueError("Choose positive integer programmable pump caps.")
    if not all(isfinite(v) and v>0 for v in (span_thz,pitch_ghz)):
        raise ValueError("Use a finite positive pitch and pump span.")
    width_rows = [_width(n,pitch_ghz) for n in sorted(set(widths))]
    energy_rows = {}
    max_width = min(max(caps), 1+floor(span_thz*1000/pitch_ghz+1e-12))
    for n in range(2,max_width+1):
        k = best_branches(n)
        serial = _serial(n,pitch_ghz)
        energy_rows[n] = dict(grouped_sfg=(sfg_point(n,k,4)["electrical_fj_mac"],k,True),
                              stored_sfg=(sfg_point(n,1,4)["electrical_fj_mac"],1,True),
                              serial_fwm_balanced=(serial["electrical_fj_mac"],1,
                                                   serial["within_noise_allowance"]))
    by_width = {r["width"]:r for r in width_rows}
    doubling = []
    for n, row in by_width.items():
        if 2*n not in by_width:
            continue
        twice = by_width[2*n]
        changes = {}
        for family in ("sfg_stored","sfg_grouped","serial_fwm_balanced"):
            a, b = row[family], twice[family]
            if family != "serial_fwm_balanced":
                a, b = a["4"], b["4"]
            ratio = b["electrical_pj_vector"]/a["electrical_pj_vector"]
            changes[family] = dict(vector_energy_ratio=ratio, fj_mac_ratio=ratio/4,
                                   local_vector_energy_scaling_exponent=log2(ratio))
        doubling.append(dict(width=n,doubled_width=2*n,families=changes))
    return dict(
        assumptions=dict(viability_target_fj_mac=10., native_photons_per_unit=PHOTONS_PER_UNIT,
            nominal_native_wavelength_nm=1540, pitch_ghz=pitch_ghz, pump_span_thz=span_thz,
            native_packet_ps=1000/pitch_ghz, quantum_limited_amp_noise_allowance=FIELD_RMS,
            available_output_gain_db_assumed=GAIN_DB, noise_only_max_gain_db=10*log10(NOISE_LIMITED_GAIN),
            wall_to_delivered_pump=PUMP_WALL_EFFICIENCY, wall_to_added_coherent_output=SOA,
            sfg_reference_slope_per_pj=SLOPE_PER_PJ, sfg_data_and_idler_hop_db=[DATA_HOP_DB,IDLER_HOP_DB],
            fwm_signal_return_loss_db=DATA_HOP_DB,
            fwm_controls=_fwm_controls(pitch_ghz), nominal_vector_rate_gvec_s=1., independent_dense_weights=True,
            end_to_end_energy_fj_mac=None, loaded_native_gain_verified=False),
        interpretation=[
            "All costs are partial electrical estimates for one useful N²-MAC vector. The SFG cases "
            "use a tight worst-case pump normalization over unit-row matrices, expected unit mean "
            "square output per coordinate, a common terminal amplifier and the same fixed brightness. "
            "Energy variance from the weight source, fixed bias, timing, phase locks, routing excess, "
            "translation/folding, source encoding and full-comb saturation are unpriced.",
            "No electrical threshold censors operating points. Rows require unit nominal gain and fit the "
            "declared amplifier-only noise allowance in the linear model. Precision under loaded nonlinear "
            "propagation and device saturation are independent checks. A lower bound below 10 fJ/MAC "
            "would leave the complete-stage energy open.",
            "The FWM width sweep is for balanced unitary factors and calibrated fixed pump product. "
            "Its two pump powers are rebalanced for matched 25% wall delivery, a shared gain medium "
            "restores the circulating native brightness each visit including the common signal return "
            "loss on inter-visit boundaries, and the archived balanced accumulated "
            "noise estimate includes spontaneous light and a 5 dB noise figure. Arbitrary fitted factors "
            "need different gains, noise and power. Only the N=8 two-program panel prices fitted factors.",
            "One non-interleaved packet per core, matched max(320 ps, 2T+160 ps) per traversal and whole "
            "core replication at 1 Gvector/s. Throughput per installed compute guide is conditional on "
            "this schedule. Guide counts exclude auxiliary frequency translators. Parallel branches use "
            "the same spectral addresses, and require independently shaped simultaneous pump combs.",
            "Cap summaries search every admitted integer width, use 4x SFG slope and count independently "
            "programmable source teeth. FWM also requires a fixed optical reference. Raw idler spans are "
            "reported separately. Energy ratios across native widths describe size scaling. Matched-width "
            "ratios between the two SFG schedules isolate the effect of the architecture."
        ],
        first_width_where_parallel_sfg_uses_less_pump=next((n for n in energy_rows
                if energy_rows[n]["grouped_sfg"][1]>1),None),
        width_normalized_scaling=_normalized_scaling(max_width),
        widths=width_rows, doubling=doubling,
        repeated_mlp_energy=workload_panel(width_rows, _fwm_controls(pitch_ghz),
                                          launch_efficiency=PUMP_WALL_EFFICIENCY,
                                          **(pump_workload or {})),
        pump_caps=[_cap_summary(c,pitch_ghz,span_thz,energy_rows) for c in caps],
        matched_supplied_dense_fwm=_same_dense_input(seed,pitch_ghz) if 8 in widths else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[8,16,24,32,48,64,96,128])
    parser.add_argument("--caps", type=int, nargs="+", default=[64,128,256,516])
    parser.add_argument("--pitch-ghz", type=float, default=25.)
    parser.add_argument("--span-thz", type=float, default=6.5)
    parser.add_argument("--seed", type=int, default=261126)
    add_workload_arguments(parser)
    parser.add_argument("--resident-only", action="store_true", help="Print the repeated-MLP ledger only")
    args = parser.parse_args()
    try:
        workload = workload_options(args)
    except ValueError as error:
        parser.error(str(error))
    result = comparison(args.widths, args.caps, args.pitch_ghz, args.span_thz, args.seed, pump_workload=workload)
    print(json.dumps(result["repeated_mlp_energy"] if args.resident_only else result, indent=2, allow_nan=False))
