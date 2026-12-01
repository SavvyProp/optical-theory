"""Eight independently weighted optical stages with recurrent pump and gain state.

No gate-side projection or per-stage renormalization is inserted into the path.
The analytic W product appears only in the error/gain measurements. Independent
orthogonal cases isolate cascade accumulation at a stable target vector norm.
"""
import json,datetime
import numpy as np
from tile_packet import HERE,make_w
from loaded_fit import LoadedTaper
from taper_holdout import BASE


def run(c,seed,kind='orthogonal',calls=48,streams=1,depth=8):
    rng=np.random.default_rng(seed);m=c['m'];k=c['k'];n=m*k
    systems=[];report=[dict(num=0.,den=0.,net=0.,gain=[],pump=[],soa=[],ase=[]) for _ in range(depth)]
    for l in range(depth):
        w=make_w(rng,n,kind);op=LoadedTaper(c,w,c['device_seed']+l)
        _,mean,_=op.flow(op.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(12,n))),None,None,rng,training=True)
        st=np.full((streams,m),min(op.c['gain']+op.c['trim'],op.c['cap_gain'])*np.log(10)/10)
        systems.append([op,w,None,mean,st])
    for j in range(calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(streams,n));y=systems[0][0].encode(x)
        for p,entry in zip(report,systems):
            op,w,ret,mean,state=entry
            if j and j%c['reads']==0:ret=None
            if c.get('layer_phase_rad',0.):y*=np.exp(1j*rng.normal(0,c['layer_phase_rad'],(streams,m,1)))
            if c.get('layer_delay_fs',0.):
                d=rng.normal(0,c['layer_delay_fs']*op.c['pitch']*1e-6,(streams,m,1))
                # Different rail carrier offsets share one external phase lock.
                f=op.axis[None,None,:]+op.s*np.arange(m)[None,:,None]
                y=np.fft.ifft(np.fft.fft(y,axis=-1)*np.exp(-2j*np.pi*d*f),axis=-1)
            target=op.encode(x@w.T);local=op.encode(op.decode(y).conj()@w.T)
            raw,entry[2],stats=op.flow(y,ret,mean,rng)
            y,clean,entry[4],soa,ase,_=op.amplifier(raw,state,rng)
            rel=np.vdot(target,y)/max(1e-28,np.vdot(target,target).real)
            gain=np.sum(clean*local.conj(),axis=(1,2))/np.maximum(1e-28,np.sum(abs(local)**2,axis=(1,2)))
            p['num']+=np.linalg.norm(y-target)**2;p['den']+=np.linalg.norm(target)**2
            p['net']+=20*np.log10(max(1e-30,abs(rel)));p['gain'].extend((20*np.log10(np.maximum(1e-30,abs(gain)))).tolist())
            p['pump'].append(stats['pump_pJ']);p['soa'].append(soa);p['ase'].append(ase);x=x@w.T
    rows=[]
    for j,p in enumerate(report,1):
        R=c['reads'];E=(p['pump'][0]+(R-1)*np.mean(p['pump'][1:]))/R
        rows.append(dict(depth=j,full_RMS=np.sqrt(p['num']/p['den']),cumulative_mean_projection_dB=p['net']/calls,
                    min_local_clean_gain_dB=min(p['gain']),core_fJ_MAC=(E+np.mean(p['soa'])+np.mean(p['ase']))*1000/n**2))
    return dict(seed=seed,matrix=kind,calls=calls,streams=streams,stage=rows,config=c)


def main():
    pm=np.pi/8;cases=[('dense flat',{},'dense'),('orthogonal flat',{},'orthogonal'),('orthogonal quadratic',dict(rail_phase=pm,spectral_phase=pm,cross_phase=2*pm),'orthogonal'),
      ('orthogonal quadratic nsp2.3',dict(rail_phase=pm,spectral_phase=pm,cross_phase=2*pm,nsp=2.3,brightness=320000.,gain=26.5),'orthogonal'),
      ('orthogonal with handoff ripple',dict(rail_phase=pm,spectral_phase=pm,cross_phase=2*pm,nsp=1.6,layer_phase_rad=.015,layer_delay_fs=7.),'orthogonal')]
    file=HERE/'eight-stage.jsonl';done=set()
    if file.exists():done={(d['case'],d['seed']) for d in (json.loads(z) for z in file.open())}
    with file.open('a',buffering=1) as f:
        for seed in [41317549,7501206]:
            for name,override,kind in cases:
                if (name,seed) in done:continue
                c={**BASE,'device_seed':701,**override};r=run(c,seed,kind,48,1)
                f.write(json.dumps(dict(case=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
