"""Frozen measured-price, finite-vacuum panels for novel restoration variants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from datetime import datetime,timezone
import csv,json,itertools
from pathlib import Path
import numpy as np

from cascade import Candidate, evaluate
from finite_prior import metric,score,reference

HERE=Path(__file__).resolve().parent

def jobs(c,kind):
    if kind=='brightness':
        for b,g,amp in itertools.product([125000.,250000.,500000.,750000.,1000000.,1500000.,2000000.],
                                         [-3.,0.,3.],[-1.,0.,1.]):
            # A factor of 2 in launched carrier photons pays for 3.01 dB more
            # final output power gain at unchanged seed-vacuum-limited SNR.
            corr=10*np.log10(b/c.brightness)
            yield replace(c,brightness=b,loss_db=c.loss_db+corr+g,
                          input_gain_db=max(1.,c.input_gain_db+amp),
                          input_length_mm=c.input_length_mm*(c.brightness/b)**.28,
                          output_length_mm=c.output_length_mm*(c.brightness/b)**.25),'dense'
    elif kind=='two-front':
        for scale,first,second,total in itertools.product([.64,.85,1.05],[.32,.55,.73],[.45,.72,1.],[10.,12.,14.]):
            yield replace(c,input_gain_db=total,input_length_mm=scale,front_first_fraction=first,
                          front_second_length_ratio=second,front_second_feed_scale=1.0),'dense'
    elif kind=='concentration':
        for copies,rail,kind in itertools.product([1,2,4,8],[False,True],
                      ['dense','focus','hidden_focus','single_coordinate','coordinate-64']):
            for bank in (['both','output'] if copies>1 else ['both']):
                yield replace(c,output_copies=copies,input_copies=copies if bank=='both' else 1,
                    input_feed_scale=c.input_feed_scale/(copies if bank=='both' else 1),
                    output_feed_loading=c.output_feed_loading/copies,rail_mixers=rail),kind
    elif kind=='dispersion':
        for d,challenge in itertools.product([0.,2.,4.,8.,12.,16.],
             ['dense','focus','single_coordinate','coordinate-32','coordinate-64','coordinate-96']):
            yield replace(c,rail_mixers=True,output_dispersion_edge_ps=d),challenge
    else: raise ValueError(kind)

def run(t):
    idx,c,kind,label,ref,seed,calls=t
    c=replace(c,matrix_noise_factor=1+.2186*10**((40-c.loss_db-c.input_gain_db+c.mask_boost_db)/10))
    try:
        m=metric((c,seed,calls,kind,ref))
        return dict(i=idx,case=label,stress=kind,seed=seed,calls=calls,**m,score=score(m),settings=json.dumps(asdict(c),separators=(',',':')),error='')
    except (ValueError,ArithmeticError,FloatingPointError) as e:
        return dict(i=idx,case=label,stress=kind,seed=seed,calls=calls,error=str(e),settings=json.dumps(asdict(c),separators=(',',':')))

def main():
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=2);a.add_argument('--calls',type=int,default=5)
    a.add_argument('--cases',nargs='+',default=['brightness','two-front','concentration','dispersion'])
    a.add_argument('--out',default='variants');a.add_argument('--seed',type=int,default=62039)
    a.add_argument('--settings',type=Path);a=a.parse_args()
    dest=HERE/a.out;dest.mkdir(exist_ok=True)
    if a.settings:c=Candidate(**json.loads(a.settings.read_text()))
    else:
        with (HERE/'finite-prior.csv').open() as f:rows=[r for r in csv.DictReader(f) if not r['error']]
        row=min(rows,key=lambda r:float(r['score']))
        c=Candidate(**json.loads(row['settings']))
    ref=float(np.median(list(reference().values())))
    (dest/'base.json').write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),base=asdict(c),reference=ref),indent=2)+'\n')
    tasks=([i,s,stress,label,ref,a.seed,a.calls] for i,(s,stress,label) in enumerate((s,k,label) for label in a.cases for s,k in jobs(c,label)))
    with ProcessPoolExecutor(a.workers) as ex,(dest/'trials.csv').open('w') as f:
        cols=['i','case','stress','seed','calls','sum_fj_mac','matrix_fj_mac','amps_fj_mac','rms1','rms2','gain','peak','score','settings','error']
        w=csv.DictWriter(f,cols);w.writeheader()
        for row in ex.map(run,tasks):w.writerow(row);f.flush()

if __name__=='__main__':main()
