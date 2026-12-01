"""Sequential calibrated-QPM and post-calibration-drift controls at matched optical settings."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
CAMPAIGN=HERE.parents[1]
base=json.loads((HERE.parent/"fig2-lengths/fig2-l065.config.json").read_text())
for label,length,actual,calibrated in (
        ("l065-plus",.65,.35,.35),("l065-minus",.65,-.35,-.35),
        ("l065-untracked-plus",.65,.35,0.),("l090-center",.9,0.,0.),
        ("l090-plus",.9,.35,.35),("l090-minus",.9,-.35,-.35),
        ("l105-center",1.05,0.,0.),("l105-minus",1.05,-.35,-.35),("l105-plus",1.05,.35,.35)):
    config=dict(base,length_mm=length,phase_mismatch_rad_mm=actual,calibrated_phase_mismatch_rad_mm=calibrated)
    path=HERE/(label+".config.json")
    out=HERE/(label+".json")
    path.write_text(json.dumps(config,indent=2)+"\n")
    if not out.exists():
        subprocess.run([sys.executable,str(CAMPAIGN/"replay.py"),"--config",str(path),"--out",str(out)],check=True)
