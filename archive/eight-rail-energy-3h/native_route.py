"""Lap-by-lap native signal and partial-return budgets for the trainable eight-rail cell."""
from math import isfinite

SPEED = .299792458
REFERENCE_NG = 2.2
MODES = ("signal","partial")


def native_flight(rf_mm, guide_mm, ng_signal, ng_partial, *, frame_selector_mm=4.):
    if min(rf_mm,guide_mm,ng_signal,ng_partial)<=0 or frame_selector_mm<0:
        raise ValueError("Active lengths and group indices must be positive.")
    # All lengths except the actual nonlinear guide are native equivalent at 2.2.
    common = rf_mm + 1.8 + 3.
    result = dict(signal=((200+1000/(24*132))*SPEED-guide_mm*ng_signal)/REFERENCE_NG-common,
                  partial=(200*SPEED-guide_mm*ng_partial)/REFERENCE_NG-common-frame_selector_mm)
    if min(result.values()) < 0:
        raise ValueError("No passive path can complete the two modal lap periods.")
    return result


def return_loss_budget(rf_mm, guide_mm, ng_signal=2.437, ng_partial=2.281, *,
                       spool_db_cm, spool_ng=REFERENCE_NG, fast_excess_db=.025, electrode_db_cm=.15,
                       fast_total_db=None, fast_total_reference_mm=None, mode_interface_db=.015, native_dichroic_db=.01, phase_trim_db=.005,
                       heterogeneous_interface_count=0, heterogeneous_interface_db=0.,
                       frame_selector_total_db=.04, frame_selector_mm=4., prior_extra_native_db=0.,
                       prior_extra_signal_db=0., prior_extra_partial_db=0.):
    """Return absolute passive lap losses, individual terms, and replay settings.

    Each read lap contains exactly one fast MZI, two native mode access
    interfaces and two native-band traversals of pump dichroics. The write-input
    frame selector is in the partial-return arm. All complete component losses
    include their body. The remaining 3-mm access/bend reserve is charged once
    at the spool propagation rate. Guide propagation is applied in replay.py.
    """
    nonnegative = (spool_db_cm,fast_excess_db,electrode_db_cm,mode_interface_db,native_dichroic_db,
                   phase_trim_db,heterogeneous_interface_count,heterogeneous_interface_db,frame_selector_total_db)
    if any(not isfinite(x) or x<0 for x in nonnegative) or not isfinite(spool_ng) or spool_ng<=0:
        raise ValueError("Invalid return attenuation, count or group index.")
    if int(heterogeneous_interface_count)!=heterogeneous_interface_count:
        raise ValueError("Interface count must be integral.")
    if fast_total_db is not None and (not isfinite(fast_total_db) or fast_total_db<0):
        raise ValueError("A complete MZI insertion must be nonnegative.")
    if fast_total_reference_mm is not None and (fast_total_db is None or not isfinite(fast_total_reference_mm) or fast_total_reference_mm<=0):
        raise ValueError("A complete-MZI reference length requires positive length and measured total insertion.")
    if frame_selector_mm == 0. and frame_selector_total_db != 0.:
        raise ValueError("A removed selector has no insertion to charge.")
    flight = native_flight(rf_mm, guide_mm, ng_signal, ng_partial, frame_selector_mm=frame_selector_mm)
    old = .15 + (rf_mm-1.9)*.15/10
    pieces, absolute, delta = {}, {}, {}
    spool_lengths = {key: flight[key]*REFERENCE_NG/spool_ng for key in MODES}
    for key in MODES:
        detail = dict(passive_spool=spool_lengths[key]*spool_db_cm/10, local_bends_access=3*spool_db_cm/10,
                      two_native_mode_interfaces=2*mode_interface_db, two_native_dichroic_passes=2*native_dichroic_db,
                      phase_trim=phase_trim_db, host_interfaces=heterogeneous_interface_count*heterogeneous_interface_db,
                      partial_frame_selector=frame_selector_total_db if key=="partial" else 0.)
        if fast_total_db is None:
            detail.update(fast_access_excess=fast_excess_db, fast_electrode=rf_mm*electrode_db_cm/10)
        else:
            # If a total device loss was specified at a reference length, only
            # add the incremental electrode propagation beyond that reference.
            ref=rf_mm if fast_total_reference_mm is None else fast_total_reference_mm
            detail["complete_fast_MZI"]=fast_total_db + (rf_mm-ref)*electrode_db_cm/10
            if detail["complete_fast_MZI"]<0:
                raise ValueError("Full switch reference leaves a negative extrapolated insertion.")
        absolute[key]=sum(detail.values())
        delta[key]=absolute[key]-old
        pieces[key]=detail
    previous=dict(signal=prior_extra_signal_db,partial=prior_extra_partial_db)
    selected={k:absolute[k]+prior_extra_native_db+previous[k] for k in MODES}
    return dict(native_spool_mm=spool_lengths, parts_db_per_lap=pieces, original_native_route_db=old,
                replacement_native_route_db=absolute, adjustment_db_per_lap=delta,
                configured_native_return_db_excluding_guide=selected,
                replay_overrides=dict(extra_native_return_db=prior_extra_native_db,
                                      extra_signal_return_db=prior_extra_signal_db+delta["signal"],
                                      extra_partial_return_db=prior_extra_partial_db+delta["partial"]))


# The first scenario is a target, with .08 dB aggregate fast access/couplers/trim.
# An engineered monolithic low-loss host eliminates changes of optical platform.
# A silicon nitride spool in a different device layer crosses two interfaces.
# The latter two scenarios use the measured magnitude for the slow selector and
# the full fast MZI. The MZI is a proxy at a different RF speed and optical mode.
ROUTES = {
    "integrated_low_loss_target": dict(spool_db_cm=.035, frame_selector_total_db=.04),
    "hybrid_spiral_and_two_transitions": dict(spool_db_cm=.024, heterogeneous_interface_count=2,
            heterogeneous_interface_db=.08, fast_total_db=.15, fast_total_reference_mm=4.5, frame_selector_total_db=.15),
    "monolithic_place_spiral": dict(spool_db_cm=.036, fast_total_db=.15, fast_total_reference_mm=4.5, frame_selector_total_db=.15),
    "monolithic_tfln_spiral": dict(spool_db_cm=.20, fast_total_db=.15, fast_total_reference_mm=4.5, frame_selector_total_db=.15),
}

def scenario_budget(name, rf_mm, guide_mm, ng_signal, ng_partial, *, error_through_release=False,
                    extra_native_db=0., extra_signal_db=0., extra_partial_db=0.):
    """Resolve a route scenario at the effective optical dimensions of this trial."""
    if min(extra_native_db,extra_signal_db,extra_partial_db)<0:
        raise ValueError("Independent additions to a named passive route must have nonnegative losses.")
    if name not in ROUTES:
        raise ValueError(f"Unknown physical native-route scenario {name!r}.")
    options=ROUTES[name].copy()
    if error_through_release:
        options.update(frame_selector_mm=0.,frame_selector_total_db=0.)
    budget=return_loss_budget(rf_mm,guide_mm,ng_signal,ng_partial,**options,
                              prior_extra_native_db=extra_native_db,prior_extra_signal_db=extra_signal_db,
                              prior_extra_partial_db=extra_partial_db)
    return dict(budget,scenario=name,error_through_release=error_through_release,
                topology="fourth_port_release" if error_through_release else "separate_partial_error_selector",
                independent_extra_losses_db=dict(both=extra_native_db,signal=extra_signal_db,partial=extra_partial_db),
                route_assumptions=options)
