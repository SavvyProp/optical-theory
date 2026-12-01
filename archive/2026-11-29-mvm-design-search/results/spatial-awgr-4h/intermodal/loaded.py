"""Probe the finite MVM with a scalar-geometry candidate and physically priced mode converters."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
import json
import random
import time
import warnings
import numpy as np
from search import ModalCoupon,HERE,exact_native,parasite_bound
from sectored import Config,run,walks

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    base=json.loads((HERE.parent/'modes/frozen-pilot.json').read_text())['pilot-64']
    rows=[json.loads(x) for x in (HERE/'geometries.jsonl').open()]
    state=HERE/'loaded-status.json';old=json.loads(state.read_text()) if state.exists() else {}
    i=old.get('trials',0);bad=old.get('failures',0);elite=old.get('best',{})
    with (HERE/'loaded.jsonl').open('a',buffering=1) as fp:
        while time.time()<end:
            start=time.time();rng=random.Random(510293+i)
            front=json.loads((HERE/'frontier.json').read_text())['best']
            key=rng.choice([k for k in front if '-stride0-' in k]);pick=front[key];m,k=pick['weak']['modes'],pick['weak']['teeth']
            idx=pick['geometry_index'];geom=rows[idx];flip=pick['reverse']
            dev=ModalCoupon(**(pick['coupon']|dict(native_mux_db=pick['pair_mux_db'])))
            pitch=pick['weak']['pitch']
            group=f'{m}x{k}-{key.split("-",3)[-1]}'
            c=Config(**(base|dict(modes=m,teeth=k,parallel=rng.choice([2,4,8]),route='travel',
                        slope=.032,gain_db=rng.uniform(24.5,29.),trim_db=rng.uniform(.2,.8),
                        slot_ps=max(2000/pitch+20,rng.choice([130.,160.,200.])),spacing_ghz=pitch,
                        isolation_db=rng.choice([22.,28.,36.,42.]),facet_offset=.2,
                        pump_lap_db=(1.8 if 'projection' in key else 3.),
                        idler_lap_db=.075,lap_db=.075,terminal_fit=rng.choice([0.,1.]),
                        guard_fit=1.,gate_mm=1.9,pitch_mm=.035,
                        samples_per_tooth=5,min_samples=80,slices=3,steps=4)))
            mode='search'
            if group in elite and rng.random()<.55:
                rec=elite[group];c=Config(**rec['c']);dev=ModalCoupon(**rec['dev'])
                idx=rec['idx'];geom=rows[idx];flip=rec['flip'];pitch=c.spacing_ghz
                if i%7==0:mode='holdout'
                else:c=replace(c,trim_db=min(1.2,max(.05,c.trim_db+rng.gauss(0,.15))),
                               gain_db=min(29.5,max(22.,c.gain_db+rng.gauss(0,.6))))
            calls=96 if mode=='holdout' else 5;row=dict(i=i,phase=mode,group=group,geometry_index=idx)
            try:
                ex=exact_native(geom,dev.length_mm/dev.segments,k,pitch,flip)
                ts,ti=walks(dev);jj=(np.arange(k)-(k-1)/2)*pitch/1000
                target=np.sinc((ts*jj[None,:]+(ts-ti)*jj[:,None])/dev.segments)
                worst=np.max(abs(ex-target));par=parasite_bound(geom,dev.length_mm/dev.segments,(k-1)*pitch/1000)
                if worst>.18 or par>.1:raise ValueError('Higher dispersion or unwanted mode trips exceed qualification range')
                with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning);r=run(c,dev,821563+i*53,calls)
                json.dumps(r,allow_nan=False)
                a,b=r['stages'];score=max(a['fj_mac'],b['fj_mac'])+160*max(0,a['full_rms']-.1)+95*max(0,b['full_rms']-.15)+4*max(0,-.1-min(a['min_local_gain_db'],b['min_local_gain_db']))
                row.update(r,exact_vs_linear_max_field=worst,competing_mode_amplitude_bound=par,score=score)
                if mode=='search' and (group not in elite or score<elite[group]['score']):
                    elite[group]=dict(score=score,i=i,c=asdict(c),dev=asdict(dev),idx=idx,flip=flip)
            except (ArithmeticError,ValueError,KeyError) as err:
                row.update(config=asdict(c),coupon=asdict(dev),failed=str(err));bad+=1
            row['elapsed_s']=time.time()-start;row['utc']=datetime.now(timezone.utc).isoformat()
            fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');i+=1
            if i%8==0 or time.time()>=end:
                tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=bad,best=elite,utc=row['utc'],complete=time.time()>=end)));tmp.replace(state)
if __name__=='__main__':main()
