"""Residual native storage-waveguide curvature after the intended dispersion design.

The requested beta2 is the residual per physical mm of adjustable passive spool
after implementing any specified guide-GDD compensation. Group delay at the
central frequency and carrier phase are assumed trimmed. A fixed error in the
optical calibration can be different on the two independently routed arms.
"""
from math import isfinite, pi

from native_route import native_flight


def dispersion_budget(cfg):
    physical = dict(signal=cfg.passive_signal_beta2_ps2_km, partial=cfg.passive_partial_beta2_ps2_km)
    estimates = dict(signal=cfg.calibrated_passive_signal_beta2_ps2_km,
                     partial=cfg.calibrated_passive_partial_beta2_ps2_km)
    if not any(physical.values()) and all(v is None or v==0. for v in estimates.values()):
        return None
    paths=native_flight(cfg.rf_mm,cfg.length_mm,cfg.ng_signal,cfg.ng_partial,
                        frame_selector_mm=0. if cfg.error_through_release else 4.)
    bands={}
    for arm,actual in physical.items():
        model=actual if estimates[arm] is None else estimates[arm]
        if not isfinite(actual) or not isfinite(model):
            raise ValueError("Residual and calibrated native-spool GVD must be finite.")
        mm=paths[arm]  # n_g = 2.2 in the named native-spool geometry
        gdd=actual*mm/1e6
        estimated=model*mm/1e6
        edge_w=2*pi*(131*.024/2)
        bands[arm]=dict(spool_mm=mm, actual_beta2_ps2_km=actual,calibrated_beta2_ps2_km=model,
                        physical_gdd_ps2_per_spool=gdd,calibrated_gdd_ps2_per_spool=estimated,
                        unknown_gdd_ps2_per_spool=gdd-estimated,
                        edge_phase_after_66_laps_rad=.5*edge_w**2*66*gdd,
                        unknown_edge_phase_after_66_laps_rad=.5*edge_w**2*66*(gdd-estimated))
    return bands
