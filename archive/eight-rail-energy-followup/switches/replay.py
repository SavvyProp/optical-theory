"""Pass through to archived Wigner replay with explicit native switch and loss assumptions."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
p.add_argument('--base-loss',type=float,default=.15)
p.add_argument('--vpi-mm',type=float,default=23.)
p.add_argument('--prop',type=float,default=.15)
p.add_argument('--skin',type=float,default=.26)
p.add_argument('--ramp',type=float,default=4.5)
p.add_argument('--weight-loss',type=float,default=1.08)
p.add_argument('--rf-eff',type=float,default=.65)
p.add_argument('--u-ret',type=float,default=.84)
p.add_argument('--plateau-drive',action='store_true')
a, sys.argv[1:]=p.parse_known_args()
base=Path('archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split').resolve()
sys.path.insert(0,str(base/'training-evaluation'))
import type_ii_read as tr
import rf_drive as rf
original_electrode=rf.Electrode
original_run=tr.wave.run
original_platform=rf.platform
original_init=tr.MaterialBanks.__init__
native={}
def electrode(*args,**kwargs):
    kwargs.update(vpi_length=a.vpi_mm,prop_db_cm=a.prop,skin=a.skin,desired_ramp=a.ramp,efficiency=a.rf_eff)
    return original_electrode(*args,**kwargs)
def platform(*args,**kwargs):
    d=original_platform(*args,**kwargs)
    for k in ('conservative_plateau_isolation_db','driver_wall_pj_vector','rf_terminations','extra_port_loss_db','edge_ps','guard_ps','deskew_area_mm2'):
        native[k]=d[k]
    native['peak_v']=max(w['peak_v'] for w in d['waveforms'])
    return d
def execute(opts):
    # a.base_loss is the total native return loss at the original 1.9-mm
    # geometry and excludes the material guide; the archive applies the
    # incremental electrode propagation correction at the selected length.
    opts.loss=a.base_loss
    # Row OPA keeps its archived 1.08 dB return in every case.
    return original_run(opts)
def init(self,c,*args,**kwargs):
    for key in ('lap_db','idler_db','last_signal_return_db','last_idler_return_db','gate_db','port_db'):
        native[key]=c[key]
    c=dict(c,u_ret=a.u_ret,return_db=a.weight_loss)
    return original_init(self,c,*args,**kwargs)
out=Path(sys.argv[sys.argv.index('--out')+1])
from contextlib import nullcontext
from optimal_rf import pulse as plateau_pulse
waveform_patch=patch.object(rf,'pulse',plateau_pulse) if a.plateau_drive else nullcontext()
with waveform_patch,patch.object(rf,'Electrode',electrode),patch.object(tr.wave,'run',execute),patch.object(rf,'platform',platform),patch.object(tr.MaterialBanks,'__init__',init):
    runpy.run_path('archive/eight-rail-forward-energy/soa_replay.py',run_name='__main__')
d=json.loads(out.read_text()); d['native_switch_assumptions']=vars(a); d['native_switch_result']=native
out.write_text(json.dumps(d,indent=2)+'\n')
