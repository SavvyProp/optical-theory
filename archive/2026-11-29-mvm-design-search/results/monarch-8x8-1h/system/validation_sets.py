"""Predeclare matched-port operating points; independent matrix seeds are drawn afterward."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
base=json.loads((HERE/'frozen.json').read_text())['coarse cooperative relative active fold']
base.update(star_output=True,ingress_delays=True,wrap_output='active',extra_pump_bins=64,ridge=.003,outer_bins=3.,edge_comp=0.,walk_ps=.15,idler_walk_ps=0.,distributed=True,slices=6,issue_ns=.9,isolation_db=40,facet_jitter=.03,edge_ps=1.5,cap_db=30.,terminal_pad=2,u_ret=.84,center_capture=True,capture_gate=True,delay_jitter_fs=3.,samples=384,calls=96,bright=180000)
def suite(name,configs):
    (HERE/(name+'.json')).write_text(json.dumps({k:dict(base,**v) for k,v in configs.items()},indent=1)+'\n')
suite('star-final-a',{
    'star aggressive, lower gain':dict(port_db=1.4,lap_db=.15,gain_db=27.5,trim_db=1.0),
    'star aggressive, balanced':dict(port_db=1.4,lap_db=.15,gain_db=28.5,trim_db=1.0),
    'star intermediate':dict(port_db=2.5,lap_db=.30,gain_db=28,trim_db=.80),
    'star probable insertion, 40 dB isolation':dict(port_db=3.9,lap_db=.60,gain_db=28.5,trim_db=.5),
    'star probable insertion, 30 dB isolation':dict(port_db=3.9,lap_db=.60,gain_db=28.5,trim_db=.5,isolation_db=30)})
suite('star-final-b',{
    'star fresh weights':dict(port_db=1.4,lap_db=.15,gain_db=28.5,trim_db=.95,reads=1),
    'star 6 dB pump return':dict(port_db=1.4,lap_db=.15,gain_db=28.5,trim_db=.95,pump_lap_db=6.,u_ret=.48),
    'star lower slope':dict(port_db=1.4,lap_db=.15,gain_db=28.5,trim_db=1.,slope=.008),
    'star 50 GHz':dict(port_db=1.4,lap_db=.15,gain_db=27.5,trim_db=1.2,spacing_ghz=50),
    'star coupon dispersion':dict(port_db=2.5,lap_db=.30,gain_db=28.5,trim_db=1.35,walk_ps=.133,idler_walk_ps=-2.08,ridge=.025,slices=12)})
suite('prior-final',{
    'strict coprime router 25 GHz':dict(star_output=False,ingress_delays=False,coarse_output=False,wrap_output='active',extra_pump_bins=None,port_db=1.4,lap_db=.15,gain_db=28,trim_db=.9,samples=360,issue_ns=1.1),
    'coarse adaptive output fold':dict(star_output=False,ingress_delays=False,wrap_output='adaptive fold',edge_comp=1.,port_db=1.4,lap_db=.15,gain_db=28.5,trim_db=1.0),
    'strict contiguous block':dict(star_output=False,ingress_delays=False,wrap_output='active',extra_pump_bins=0,port_db=1.4,lap_db=.15,gain_db=28.5,trim_db=.75)})
