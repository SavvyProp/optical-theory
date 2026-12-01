"""Retune the one-array operating point, then propagate independent seeds and signed spool dispersion."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def main(wait,deadline):
    if wait:
        while not list(HERE.glob("balanced-*-fit6.json")):
            if deadline and datetime.now(timezone.utc)>=deadline:
                return
            time.sleep(10)
    reference=json.loads((HERE/"routed-normal.config.json").read_text())
    def evaluate(tag,card,boost,reg,steps,seed,calls,nodes,gvd=0.,challenge="dense"):
        out=HERE/("qualified-"+tag+".json")
        if out.exists():
            return json.loads(out.read_text())
        if deadline and (deadline-datetime.now(timezone.utc)).total_seconds()<300:
            return
        cfg=dict(reference,**card)
        if gvd:
            cfg.update(passive_signal_beta2_ps2_km=gvd,passive_partial_beta2_ps2_km=gvd)
        path=HERE/("qualified-"+tag+".config.json")
        path.write_text(json.dumps(cfg,indent=2)+"\n")
        cmd=[sys.executable,str(HERE/"physical.py"),"--config",str(path),"--out",str(out),"--balanced",
             "--mask-ridge",".015","--fit-steps",str(steps),"--fit-reg",str(reg),
             "--row-boost-db",str(boost),"--seed",str(seed),"--calls",str(calls),"--nodes",str(nodes),
             "--challenge",challenge]
        print("Starting",tag,flush=True)
        subprocess.run(cmd,check=True)
        return json.loads(out.read_text())
    # The signal/row gains and matrix drive remain tied to the same optical
    # handoff brightness. The field fit runs offline once per programmed W.
    candidates=[
        ("quiet",{},-1.25,.035,3),
        ("fit",{},0,.005,6),
        ("strong-fit",{},0,.001,12),
        ("quiet-fit",{},-1.,.005,6),
        ("stiff",dict(input_db=10.5,input_mm=.78,row_mm=4.25,mask_db=1.75),-.5,.005,6),
    ]
    scored=[]
    for cand in candidates:
        name,card,boost,reg,steps=cand
        d=evaluate(name,card,boost,reg,steps,493721,3,3)
        if d is None:
            break
        a,b=d["stages"]
        violation=max(a["whole_record_rms"]-.16,b["whole_record_rms"]-.24,
                      (-.1-min(a["min_local_gain_db"],b["min_local_gain_db"]))/10,0.)
        energy=(a["fj_mac"]+b["fj_mac"])/2
        scored.append((violation,energy,cand))
    if not scored: return
    violation,energy,(name,card,boost,reg,steps)=min(scored)
    decision=dict(selected=name,selection_seed=493721,precision_limits=[.16,.24],gain_limit_db=-.1,
                  max_normalized_target_miss=violation,screen_energy_fj_mac=energy,
                  tested=[dict(name=e[2][0],max_normalized_target_miss=e[0],energy_fj_mac=e[1]) for e in scored])
    (HERE/"qualification-selection.json").write_text(json.dumps(decision,indent=2)+"\n")
    for tag,seed,ng,challenge in [
        ("held-zero",931205,0.,"dense"),("held-neg10",931205,-10.,"dense"),
        ("held-plus50",931205,50.,"dense"),("held-zero2",190237,0.,"dense"),
        ("held-neg10b",190237,-10.,"dense"),("focus-zero",388561,0.,"focus"),
    ]:
        d=evaluate(name+"-"+tag,card,boost,reg,steps,seed,4,6,ng,challenge)
        if d is None: break


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wait-for-first-screen",action="store_true")
    ap.add_argument("--deadline-utc",type=datetime.fromisoformat)
    args=ap.parse_args()
    main(args.wait_for_first_screen,args.deadline_utc)
