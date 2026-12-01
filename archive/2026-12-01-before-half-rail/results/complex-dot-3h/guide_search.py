"""Timed selection of fixed-grating, complex weight spectra on the direct port."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("OPTICAL_MVM_RESULTS",HERE)).resolve()
ROOT = HERE.parents[1]
ARCHIVE = ROOT / 'archive'
sys.path.insert(0,str(ARCHIVE/'eight-rail-long-guides'))
from rows import mismatch

CARDS = json.loads((ARCHIVE/'eight-rail-energy-3h/materials/cards.json').read_text())
LOW = 'reference_low_loss_fig2_gvd'
MID = 'reference_moderate_loss_fig2_gvd'
MEASURED = 'kumar_measured_loss_fig2_gvd'
PITCH = .024
T = 1/PITCH
ACTIVE = (64,128,256)
LOSS_KEYS = ('native_signal_db_cm','native_idler_db_cm','high_db_cm')


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path,obj):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=1)+'\n')
    tmp.replace(path)


@lru_cache(maxsize=16)
def nodes(count):
    return np.polynomial.legendre.leggauss(count)


def packet(card_name, width, rows, row, length, padding, count=10):
    """Complex DFG overlap from each pump tooth to each direct input coordinate.

    Each guide is poled once at its group's center. Mirror the selected output
    carrier for collection through a separate-polarization conjugating idler.
    The numerical reference frame puts the center of each packet in the guide.
    """
    card=CARDS[card_name]
    pitch_indices=np.arange(width)-(width-1)/2
    signal=pitch_indices*PITCH
    idler=-signal[row]
    fold=width//rows
    center=-((row//fold)*fold+(fold-1)/2-(width-1)/2)*PITCH
    pump=signal+idler
    delta=pitch_indices[None,:]-pitch_indices[:,None]
    wp=2*np.pi*pump[None,:]
    ws=2*np.pi*signal[:,None]
    wi=2*np.pi*idler
    dk=(wp*(card['ng_high']-card['ng_signal'])-wi*(card['ng_idler']-card['ng_signal']))/.299792458
    dk=dk+.5e-6*(card['beta2_high_ps2_km']*wp**2-card['beta2_signal_ps2_km']*ws**2-card['beta2_idler_ps2_km']*wi**2)
    dk-=mismatch(0.,center,card)
    a_s,a_i,a_p=[card[k]*np.log(10)/200 for k in LOSS_KEYS]
    response=np.zeros((width,width),complex)
    points,weights=nodes(count)
    for z,weight in zip(length*(points+1)/2,weights/2):
        t=(card['ng_high']-card['ng_signal'])*(z-length/2)/.299792458
        lo=max(-T/2,t-(T+padding)/2)
        hi=min(T/2,t+(T+padding)/2)
        exposure=(hi-lo)/T*np.sinc(delta*(hi-lo)/T)*np.exp(-1j*2*np.pi*delta*(hi+lo)/(2*T))
        response+=weight*exposure*np.exp(-(a_s+a_p)*z-a_i*(length-z)+1j*dk*(z-length/2))
    return response*np.sqrt(card['eta_norm_sfg_w_inv_cm2']*(length/10)**2/(4*T))


def refill(length, card_name, coupling, reads=96, return_db=1.7):
    loss=return_db+CARDS[card_name]['high_db_cm']*length/10
    returned=coupling*10**(-loss/20)
    cold=1/(1-coupling**2)
    hot=cold*(1-returned)**2
    return hot+(cold-hot)/reads


def evaluate(rng, n, width, rows, length, pad, coupling, material):
    row=int(rng.integers(width))
    target=(rng.normal(size=width)+1j*rng.normal(size=width))/np.sqrt(2*n)
    operator=packet(material,width,rows,row,length,pad)
    mask=np.linalg.solve(operator,target.conj())
    # Share each input over N row firings; guide-stage calibration covers the
    # remaining serial loss. This component comparison has 50 dB total gain
    # and a two-word collection aperture. Whole-system gain/RF is separate.
    stages=n//width
    segment=.15+CARDS[material]['native_idler_db_cm']*length/10
    through=np.mean(10**(segment*np.arange(stages)/10))
    scale=n*4e-5
    energy=1000*np.vdot(mask,mask).real/width*scale*through*(1+pad/T)*refill(length,material,coupling)
    peak=np.max(abs(np.fft.ifft(mask,n=4*width)*4*width)**2)*scale*10**(segment*(stages-1)/10)/T
    perturb=rng.normal(0,.02,width)
    error=np.linalg.norm(operator@(mask*np.exp(1j*perturb))-target.conj())/np.linalg.norm(target)
    return float(energy),float(peak),float(error),row


def run(out,seconds):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'guide-trials.sqlite.gz').exists() and not (out/'guide-trials.sqlite').exists():
        raise ValueError('Use a fresh output directory for a new timed run.')
    db=sqlite3.connect(out/'guide-trials.sqlite',timeout=60)
    db.execute('create table if not exists trials(n int,width int,m int,length real,pad real,coupling real,material text,row_id int,matrix_fj real,peak_w real,error real,t real)')
    db.execute('create table if not exists timer(active real,started text)')
    timer=db.execute('select active,started from timer').fetchone()
    active,started=timer if timer else (0.,utc())
    if not timer:
        db.execute('insert into timer values (?,?)',(active,started));db.commit()
    index=db.execute('select count(*) from trials').fetchone()[0]
    rng=np.random.default_rng(254711+index)
    best=defaultdict(list)
    last=time.monotonic()
    next_save=last
    while active<seconds:
        n=(512,1024)[index%2]
        width=int(rng.choice(ACTIVE,p=(.25,.70,.05)))
        rows=int(rng.choice([q for q in (8,16,32,64,128) if q<=width]))
        material=str(rng.choice((LOW,MID,MEASURED),p=(.77,.18,.05)))
        bucket=best[n,width,rows,material]
        if bucket and rng.random()<.57:
            _,length,pad,coupling=bucket[int(rng.integers(len(bucket)))]
            length=float(np.clip(length+rng.choice([-.75,-.25,0,.25,.75]),2,21))
            pad=round(float(np.clip(pad+rng.normal(0,.32),0,4)),1)
            coupling=round(float(np.clip(coupling+rng.normal(0,.028),.45,.9)),2)
        else:
            length=int(rng.integers(8,85))*.25
            pad=round(float(rng.uniform(0,4)),1)
            coupling=round(float(rng.uniform(.45,.9)),2)
        e,p,err,k=evaluate(rng,n,width,rows,length,pad,coupling,material)
        key=(e*(1+max(0,p-15)/15),length,pad,coupling)
        if all(b[1:]!=key[1:] for b in bucket):
            bucket.append(key);bucket.sort();del bucket[8:]
        now=time.monotonic()
        if now-last<20:
            active+=now-last
        last=now
        db.execute('insert into trials values (?,?,?,?,?,?,?,?,?,?,?,?)',(n,width,rows,length,pad,coupling,material,k,e,p,err,time.time()))
        index+=1
        if now>=next_save or active>=seconds:
            db.execute('update timer set active=?',(active,));db.commit()
            save(out/'guide-progress.json',dict(started_utc=started,updated_utc=utc(),active_seconds=active,
                 requested_seconds=seconds,trials=index,complete=active>=seconds))
            next_save=now+12
    db.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seconds',type=float,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.out,args.seconds)
