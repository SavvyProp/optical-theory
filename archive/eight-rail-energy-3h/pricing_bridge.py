"""Apply the trainable RF schedule to a current or archived three-hour optical replay."""
from ledger import Pricing, price_stage
from rf_schedule import SCHEMA, reprice_raw_meter, separate_return_drive


def reprice_geometry(document, pricing=None):
    """Meter the actual RF firings, physical drivers and useful MACs of a reduced or paired array."""
    cfg=document["settings"]
    paired="pair" in document
    if document.get("single_parity"):
        # This physical driver already prices the retained 64 sites, all
        # four native RF windows per site and the two end banks of 8 rails.
        drive=document["rf_driver"]
        if drive.get("actuated_matrix_guides")!=64 or "partial_release_window_ps" not in drive:
            raise ValueError("A single-parity record requires its metered 64-guide release schedule.")
    elif paired:
        previous=document.get("rf_driver_legacy_common_return",document["rf_driver"])
        drive=separate_return_drive(previous,cfg["rf_mm"],cfg["rf_group"])
    else:
        raise ValueError("Expected a single-parity or paired-array record.")
    firings=2 if paired else 1
    circuits=1 if document.get("temporal_proxy") else firings
    key="batch_meter" if paired else "raw_meter"
    stages=[]
    for stage in document["stages"]:
        meter=dict(stage[key],rf_line_pj=firings*drive["rf_line_pj"],
                   rf_driver_channels=circuits*drive["rf_driver_channels"],
                   rf_pulse_schedule=drive["pulse_schedule"])
        prices=pricing if pricing is not None else Pricing.from_recorded(stage["ledger"]["pricing"])
        # Batch meters contain both vectors' MACs and optical source draws.
        # Their recorded residence counts local pair issues, not global vectors.
        ledger=price_stage(meter,cfg["reads"],cfg.get("amplifier_reads",2048),prices)
        stages.append(dict(stage,**{key:meter},ledger=ledger,fj_mac=ledger["total_fj_mac"],
                           gate_pj=firings*drive["driver_wall_pj_vector"]))
    result=dict(document,stages=stages,rf_driver=drive,rf_schedule=drive["pulse_schedule"])
    if paired:
        result["rf_meter_scope"]=("Both slot firings of one array per pair" if circuits==1
                                  else "Both arrays per completed pair")
        result.setdefault("rf_driver_legacy_common_return",document["rf_driver"])
    return result


def reprice_rf_stage(stage, legacy_drive, separate_drive, settings, pricing=None):
    """Return a copy with a corrected pulse ledger and its prior common-return comparator.

    The optical fields and pump powers are unchanged. The helper is idempotent
    and accepts records captured before the separately charged schedule existed.
    """
    meter = reprice_raw_meter(stage["raw_meter"],separate_drive,settings["rf_mm"],settings["rf_group"])
    legacy_line = meter["rf_line_pj_legacy_common"]
    legacy_channels = int(legacy_drive["rf_terminations"])
    old = dict(meter,rf_line_pj=legacy_line,rf_driver_channels=legacy_channels)
    meter = dict(meter,rf_driver_channels_legacy_common_return=legacy_channels)
    if pricing is None:
        pricing = Pricing.from_recorded(stage.get("ledger",{}).get("pricing",{}))
    updated = price_stage(meter,settings["reads"],settings.get("amplifier_reads",2048),pricing)
    prior = price_stage(old,settings["reads"],settings.get("amplifier_reads",2048),pricing)
    return dict(stage,raw_meter=meter,ledger=updated,ledger_legacy_common_return=prior,
                gate_pj_legacy_common_return=stage.get("gate_pj_legacy_common_return",stage["gate_pj"]),
                gate_pj=separate_drive["driver_wall_pj_vector"],fj_mac=updated["total_fj_mac"])


def reprice_document(document,pricing=None):
    if document.get("status")!="ok":
        return document.copy()
    if document.get("single_parity") or "pair" in document:
        return reprice_geometry(document,pricing)
    cfg = document["settings"]
    old = document.get("rf_driver_legacy_common_return",document["rf_driver"])
    recorded = document["rf_driver"]
    new = (recorded if recorded.get("pulse_schedule")==SCHEMA and "release_rf_eligible" in recorded else
           separate_return_drive(old,cfg["rf_mm"],cfg["rf_group"]))
    total = dict(old,**new)
    stages = [reprice_rf_stage(stage,old,new,cfg,pricing)
              for stage in document["stages"]]
    return dict(document,stages=stages,rf_driver=total,rf_driver_legacy_common_return=old,rf_schedule=SCHEMA)
