"""Tabulate known or stale center mismatches and preserve optical rejections."""
import csv
import json
from math import pi, sin
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from pricing_bridge import reprice_document

card=json.loads((HERE.parents[1]/"materials/cards.json").read_text())["reference_low_loss_fig2_gvd"]
def pair_aperture(length, mismatch):
    detunings=[(j-65.5)*.024 for j in range(132)]
    amplitudes=[]
    for fs in detunings:
        for fi in detunings:
            linear=(2*pi/.299792458)*((card["ng_high"]-card["ng_signal"])*fs+
                                       (card["ng_high"]-card["ng_idler"])*fi)
            quadratic=.5e-6*(2*pi)**2*(card["beta2_high_ps2_km"]*(fs+fi)**2-
                                        card["beta2_signal_ps2_km"]*fs**2-card["beta2_idler_ps2_km"]*fi**2)
            x=(linear+quadratic+mismatch)*length/2
            amplitudes.append(abs(sin(x)/x) if x else 1.)
    return min(amplitudes),sum(a<.01 for a in amplitudes)

rows=[]
sources=[("l065-center",HERE.parent/"fig2-lengths/fig2-l065.json")]
sources.extend((p.stem,p) for p in sorted(HERE.glob("l*.json")) if ".config." not in p.name)
for case,path in sources:
    doc=reprice_document(json.loads(path.read_text()))
    settings=doc["settings"]
    weak, below=pair_aperture(settings["length_mm"],settings.get("phase_mismatch_rad_mm",0.))
    row=dict(case=case,length_mm=settings["length_mm"],actual_rad_mm=settings.get("phase_mismatch_rad_mm",0.),
             calibrated_rad_mm=settings.get("calibrated_phase_mismatch_rad_mm",0.),min_actual_pair_field=weak,
             actual_pairs_below_0p01=below,status=doc["status"],
             fj_mac=None,rms_1=None,rms_2=None,min_gain_1_db=None,min_gain_2_db=None,
             rejected=doc.get("rejected",""))
    if doc["status"]=="ok":
        a,b=doc["stages"]
        row.update(fj_mac=mean((a["fj_mac"],b["fj_mac"])),rms_1=a["whole_record_rms"],
                   rms_2=b["whole_record_rms"],min_gain_1_db=a["min_local_gain_db"],
                   min_gain_2_db=b["min_local_gain_db"])
    rows.append(row)
rows.sort(key=lambda r:(r["length_mm"],r["actual_rad_mm"],r["calibrated_rad_mm"]))
with (HERE/"comparison.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
