"""Timed adaptive weak-field search of the 8-rail dot-product MVM with finite pump masks."""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"eight-rail-long-guides"))
from rows import response, mismatch, native_encoder

F, N, H = 132, 1024, 8
B = 500000.
PITCH = .024
T = 1/PITCH
CARDS = json.loads((HERE.parent/'eight-rail-energy-3h/materials/cards.json').read_text())
U = native_encoder()
DEFAULT = dict(rows=1,bands=1,depth=8,length=10.,mid_loss=.15,source_return=1.7,
               feed=.8,card='reference_low_loss_fig2_gvd',reads=96,gin=0.,gout=40.,
               hold=1,access=0.,spool=1,peak_pad=.0,pump_pad=0.,phase_error=0.)
GRID = dict(rows=[1,2,3,4,6], bands=[1,2,4], depth=[1,2,4,8],
    length=[2.5,4.,5.,6.,7.,8.,9.,10.,11.,12.,14.,16.,18.,20.,25.],
    gin=[0.,3.,6.,8.,10.,12.,15.], gout=[33.,35.,37.,38.,39.,40.,41.,42.,43.],
    feed=[.45,.55,.65,.7,.75,.8,.85,.90], hold=[1,2,3], pump_pad=[0.,.5,1.,2.],
    access=[0.,1.,2.,4.,6.], mid_loss=[.10,.15,.3,.6,1.], phase_error=[0.,.02,.05],
    card=['reference_low_loss_fig2_gvd','reference_moderate_loss_fig2_gvd','narrow_ridge_model'],
    source_return=[1.08,1.7,3.3], spool=[1,2,4,8])

def utc():
    return datetime.now(timezone.utc).isoformat()

def packet_response(card,cfg,group,residue,band,nodes=16):
    """Exact weak overlap of two rectangular packets with a constant group slip.
    Quadratic carrier dispersion is included in the loss-weighted z integral.
    Each tile's QPM center is fixed. Frequencies refer to their group midplanes.
    """
    rows=cfg['rows']; length=cfg['length']
    j=np.array_split(np.arange(residue,F,rows),cfg['bands'])[band]
    k=np.arange(group*rows,(group+1)*rows)
    js=np.tile(j,len(k)); ks=np.repeat(k,len(j))
    m=ks+js
    if len(set(m))!=len(m):
        raise ValueError('pump-address collision')
    ws=(js-65.5)*PITCH; wi=(ks-65.5)*PITCH; wp=(m-131.)*PITCH
    trim=mismatch(ws.mean(),wi.mean(),card)
    wp2=2*np.pi*wp[None,:]; ws2=2*np.pi*ws[:,None]; wi2=2*np.pi*wi[:,None]
    # Retarded frame at signal group velocity and local carrier midpoint.
    dk=(wp2*(card['ng_high']-card['ng_signal'])-wi2*(card['ng_idler']-card['ng_signal']))/.299792458
    dk+=.5e-6*(card['beta2_high_ps2_km']*wp2**2-card['beta2_signal_ps2_km']*ws2**2-card['beta2_idler_ps2_km']*wi2**2)-trim
    delta=m[None,:]-m[:,None]
    a=np.log(10)/200
    a_s,a_i,a_p=[card[s]*a for s in ('native_signal_db_cm','native_idler_db_cm','high_db_cm')]
    z,w=np.polynomial.legendre.leggauss(nodes)
    result=np.zeros(dk.shape,complex)
    for z0,weight in zip(length*(z+1)/2,w/2):
        slip=(card['ng_high']-card['ng_signal'])*(z0-length/2)/.299792458
        lo=max(-T/2,slip-(T+cfg['pump_pad'])/2)
        hi=min(T/2,slip+(T+cfg['pump_pad'])/2)
        aperture=(hi-lo)/T*np.sinc(delta*(hi-lo)/T)*np.exp(-1j*2*np.pi*delta*(hi+lo)/(2*T))
        field=np.exp(-(a_s+a_p)*z0-a_i*(length-z0)+1j*dk*(z0-length/2))
        result+=weight*aperture*field
    root_slope=np.sqrt(card['eta_norm_sfg_w_inv_cm2']*(length/10)**2/(4*T))
    return result*root_slope,j,k,m

def evaluate(c,rng):
    card=CARDS[c['card']]
    h=response(card,c['rows'],c['length'],c['bands'])
    inv=np.mean(1/abs(h)**2)
    group=int(rng.integers(F//c['rows']));residue=int(rng.integers(c['rows']));band=int(rng.integers(c['bands']))
    station,columns,outputs,addresses=packet_response(card,c,group,residue,band)
    # Native-code row samples, including cross-tooth correlations.
    block=rng.standard_normal((128,128))/np.sqrt(N)
    coeff=(U[outputs]@block@U[columns].T).ravel()
    weights=np.linalg.solve(station,coeff)
    ideal=coeff/h[np.ix_(outputs,columns)].ravel()
    correction=float(np.vdot(weights,weights).real/np.vdot(ideal,ideal).real)
    phase=np.exp(1j*rng.normal(0,c['phase_error'],len(weights)))
    mask_error=float(np.linalg.norm(station@(weights*phase)-coeff)/np.linalg.norm(coeff))
    d=c['depth']
    scale2=F*H*H*c['bands']/d*10**((c['access']-c['gin']-c['gout'])/10)*c['hold']**2
    through=c['mid_loss']+card['native_idler_db_cm']*c['length']/10
    pre=np.mean(10**(through*np.arange(d)/10))
    ret=10**(-(c['source_return']+card['high_db_cm']*c['length']/10)/20)
    u=c['feed']
    cold=1/(1-u*u);warm=(1-u*ret)**2*cold
    refill=(cold+(c['reads']-1)*warm)/c['reads']
    pump=1000/N*inv*correction*scale2*pre*refill*(1+c['pump_pad']/T)
    bins=np.zeros(512,complex);bins[addresses-addresses.min()]=weights
    peak=float(np.max(abs(np.fft.ifft(bins)*len(bins))**2)*scale2*10**(through*(d-1)/10)/T)
    noise=float(1/(2*np.sqrt(B*10**(-c['gout']/10))))
    return dict(pump=pump,peak_w=peak,phase_error=mask_error,
                quantum_single_quadrature=noise,finite_mask_price_factor=correction,
                section_count=H*H*F*c['bands']//c['spool'],serial_depth=d,
                track_area_mm2=H*H*F*c['bands']/c['spool']*c['length']*.01,
                group=group,residue=residue,subband=band,cold=cold,warm=warm)

def valid(c):
    return (F%c['rows']==0 and c['bands']<=F//c['rows'] and c['spool']<=H)

def propose(rng,index,elites,proposals):
    c=DEFAULT.copy()
    if index<=6:
        c.update([{},dict(rows=2),dict(gin=8.),dict(hold=2),dict(hold=2,gin=8.),
                  dict(hold=3,gin=12.),dict(depth=1)][index])
        return c,'controls'
    if proposals and index%3==0:
        entry=proposals[rng.integers(len(proposals))]
        c.update(entry['config'])
        return c,entry['label']
    if elites and rng.random()<.57:
        bucket=list(elites.values())[rng.integers(len(elites))]
        c.update(bucket[rng.integers(len(bucket))][1])
        keys=rng.choice(list(GRID),size=rng.integers(1,5),replace=False)
        kind='mutation'
    else:
        keys=list(GRID)
        kind='exploration'
    for k in keys:
        c[k]=GRID[k][rng.integers(len(GRID[k]))]
    return c,kind

def main():
    a=ArgumentParser();a.add_argument('--seconds',type=float,default=3600);a.add_argument('--folder',type=Path,required=True);a.add_argument('--seed',type=int,default=10241129)
    a.add_argument('--active-seconds',type=float,help='Resume a campaign until this many seconds contain numerical work; exclude workspace suspensions.')
    args=a.parse_args(); args.folder.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(args.folder/'search.sqlite',timeout=30)
    con.execute('pragma journal_mode=WAL');con.execute('pragma synchronous=NORMAL')
    con.execute('create table if not exists trials(id integer primary key,t real,kind text,config text,metrics text)')
    con.execute('create table if not exists meta(k text primary key,v text)')
    old=dict(con.execute('select k,v from meta'))
    if 'deadline' not in old:
        start=time.time();con.executemany('insert into meta values (?,?)', [('start',str(start)),('deadline',str(start+args.seconds)),('seed',str(args.seed))]);con.commit()
    deadline=float(dict(con.execute('select k,v from meta'))['deadline'])
    index=con.execute('select count(*) from trials').fetchone()[0]
    rng=np.random.default_rng(args.seed+index)
    elites=defaultdict(list);proposals=[]; mark=-1
    active=0.
    if args.active_seconds is not None:
        # Evaluations normally take milliseconds. Consecutive timestamps more
        # than eight seconds apart are conservatively treated as a full pause.
        active=con.execute('select coalesce(sum(d),0) from (select t-lag(t) over (order by id) as d from trials) where d between 0 and 8').fetchone()[0]
    last=time.time()
    while (active<args.active_seconds if args.active_seconds is not None else time.time()<deadline):
        if index%10==0:
            path=args.folder/'proposals.json'
            if path.exists() and path.stat().st_mtime!=mark:
                proposals=json.loads(path.read_text());mark=path.stat().st_mtime
        c,kind=propose(rng,index,elites,proposals)
        if not valid(c): continue
        try: m=evaluate(c,rng)
        except (np.linalg.LinAlgError,ValueError,FloatingPointError) as e:
            m=dict(rejected=str(e))
        now=time.time()
        if args.active_seconds is not None and 0<=now-last<=8: active+=now-last
        last=now
        con.execute('insert into trials values (?,?,?,?,?)',(index,now,kind,json.dumps(c,separators=(',',':')),json.dumps(m,separators=(',',':'))))
        if 'pump' in m and np.isfinite(m['pump']) and m['peak_w']<20:
            key=(c['hold'],c['card'],c['spool'],c['gin']>0,c['access']>=1)
            score=m['pump']*(1+5*max(0,m['quantum_single_quadrature']-.10)+10*max(0,m['phase_error']-.04))
            bucket=elites[key]
            if all(entry[1]!=c for entry in bucket):
                bucket.append((score,c));bucket.sort(key=lambda entry:entry[0]);del bucket[4:]
        if index%10==0: con.commit()
        index+=1
    if args.active_seconds is not None:
        con.executemany('insert or replace into meta values (?,?)',[('active_finished',str(time.time())),('active_s',str(active))])
    else:
        con.execute('insert or replace into meta values (?,?)',('finished',str(time.time())))
    con.commit();con.close()
    print(utc(), index, 'trials completed')
if __name__=='__main__':main()
