"""Full-width stationary matrix and terminal-pump replay at the native comb ports."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = REPO / 'results/spatial-awgr-4h/parametric'
sys.path.insert(0, str(MODELS))
from stationary_edge import measure, OPA, setup
from bank_geometry import schedule


def clear_metadata(geo, clear):
    # The scheduler works on one rail. Hardware geometry reports the full
    # physical port width and the replay reports useful logical TOPS separately.
    n = geo['n']
    rate = 2*n*n/geo['issue_ps']
    area = geo['area_mm2']
    geo.update(useful_TOPS=rate, intrinsic_TOPS_per_mm2=rate/area,
               installed_TOPS_50=(50//area)*rate, installed_TOPS_100=(100//area)*rate,
               dark_clear_visits=geo['physical_guides']*clear,
               added_fj_per_MAC_per_static_mW=geo['issue_ps']/n**2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--rails', type=int, default=8)
    p.add_argument('--widths', nargs='+', type=int)
    p.add_argument('--clock',type=float)
    p.add_argument('--f', type=int, default=132)
    p.add_argument('--radix', type=int, default=3)
    p.add_argument('--pitch', type=float, default=24)
    p.add_argument('--clear', type=int, default=1)
    p.add_argument('--fit', type=int, default=0)
    p.add_argument('--fit-steps', type=int, default=4)
    p.add_argument('--calls', type=int, default=4)
    p.add_argument('--seed', type=int, default=742373)
    p.add_argument('--cap',type=float,default=31.)
    p.add_argument('--gain', type=float, default=32.5)
    p.add_argument('--brightness', type=float, default=75916.39493555758)
    p.add_argument('--trim', type=float, default=.4557674422591417)
    p.add_argument('--length', type=float, default=11.334812498172543)
    p.add_argument('--excess', type=float, default=-.043851093457212054)
    p.add_argument('--slope', type=float, default=.032)
    p.add_argument('--return-db', type=float, default=1.08)
    p.add_argument('--rk',type=int,default=1)
    p.add_argument('--lap-loss',type=float,default=.15)
    p.add_argument('--bits',type=int,default=0)
    p.add_argument('--group',type=int,default=1)
    p.add_argument('--length-ratio',type=float,default=1.15)
    p.add_argument('--fresh', action='store_true')
    p.add_argument('--archive-arithmetic', action='store_true')
    p.add_argument('--probe', choices=['random','legal-focus','operator-focus'], default='random')
    p.add_argument('--resident', type=int, default=96)
    p.add_argument('--fs-ratio', type=int, default=4)
    p.add_argument('--out', type=Path, default=HERE)
    a = p.parse_args()
    if not a.archive_arithmetic:
        from fast_native import install
        install()
    if not a.widths and 1024 % a.rails: raise ValueError('Equal fully occupied logical rails required.')
    f = json.loads((MODELS/'size-refine-96-fixed.json').read_text())
    opts = dict(f['opts'], bright=a.brightness, gain_db=a.gain, cap_db=a.cap, trim_db=a.trim,
                fit_steps=a.fit_steps, slope=a.slope, return_db=a.return_db,
                lap_db=a.lap_loss,idler_db=a.lap_loss,rk_substeps=a.rk)
    clock=a.clock or 4000/a.pitch
    c, geo = setup(a.rails, a.radix, a.f, a.radix, a.pitch, 'locked',clock=clock,opts=opts)
    c['fs'] = a.fs_ratio * a.f
    if a.clear != 1:
        gr = [schedule(1,a.radix,1,a.pitch,clock,k,clear=a.clear,
                       native_F=a.f,visits=a.f//a.radix,final_return=True) for k in range(1,9)]
        frame = min((f for f in gr if f['schedule_ok'] and f['uniform_starts']),key=lambda r:r['issue_ps'])
        geo.update(frame)
        clear_metadata(geo,a.clear)
        c.update(nr_streams=frame['streams'],issue_ps=frame['issue_ps'],clear_slots=a.clear)
    op = replace(OPA(**f['o']), length_mm=a.length, pump_excess_db=a.excess, return_db=a.return_db)
    t = time.monotonic()
    from stationary_edge import RestoredBank
    from source import quantized_engine
    engine=quantized_engine(a.bits) if a.bits else RestoredBank
    chain=None
    if a.group>1:
        from physical import Chain
        from grouped import grouped_engine
        chain=Chain(group=a.group,length_ratio=a.length_ratio)
        engine=grouped_engine(engine)
    if a.widths:
        from mixed import measure_mixed
        assert sum(a.widths)==1024 and len(a.widths)==a.rails
        result = measure_mixed(c,geo,op,a.widths,f['edge'],a.seed,a.calls,fit=a.fit,
                               fresh=a.fresh,probe=a.probe,weight_life=a.resident,engine=engine,chain=chain)
    else:
        result = measure(c,geo,op,chain,1024//a.rails,f['edge'],a.seed,a.calls,fit=a.fit,
                         fresh=a.fresh,probe=a.probe,weight_life=a.resident,engine=engine)
    record = dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                  elapsed_s=time.monotonic()-t,result=result)
    dest=a.out/(a.label+'.json')
    dest.write_text(json.dumps(record,indent=1,allow_nan=False)+'\n')
    print(dest.name, round(record['elapsed_s'],1), [(round(s['with_1V_gates_fj'],3),
        round(s['whole_record_rms'],4),round(s['min_local_gain_db'],3)) for s in result['layers']], flush=True)

if __name__ == '__main__': main()
