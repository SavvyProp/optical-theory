"""Compare input replay mechanisms with all matrix, timing and amplifier settings fixed."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
RUN=HERE/"matched"


def main():
    for folder in ("settings","results","logs"):
        (RUN/folder).mkdir(parents=True,exist_ok=True)
    cases=[("tree",{"family":"tree"}),("fiber-arm",{"family":"fiber_arms","fiber_levels":1,"fiber_interface_db":.75}),
           ("fixed-four",{"family":"fixed","burst":4}),("fiber-tree",{"family":"fiber_tree","fiber_interface_db":.75}),
           ("other-burst",None)]
    for label,inputs in cases:
        for m,reference in ((32,"120-32-holdout"),(64,"119-64-holdout")):
            spec=json.loads((HERE/"replay/settings"/(reference+".json")).read_text())
            spec["input"]=inputs or dict(family="variable",burst=4 if m==32 else 8)
            spec["name"]=f"m{m}-{label}"
            cfg=RUN/"settings"/(spec["name"]+".json")
            dest=RUN/"results"/cfg.name
            if dest.exists():
                continue
            cfg.write_text(json.dumps(spec,indent=1)+"\n")
            with (RUN/"logs"/(spec["name"]+".log")).open("w") as log:
                job=subprocess.run([sys.executable,"-B",str(HERE/"system_replay.py"),str(cfg),str(dest),
                                    "--workers","2"],stdout=log,stderr=subprocess.STDOUT)
            print(spec["name"],job.returncode,flush=True)


if __name__=="__main__":
    main()
