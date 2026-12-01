"""Small-signal global native calibration of the 16-arm implementation.

Calibration learns a 64x64 field response on basis-like optical packets, then
evaluates dense unseen inputs, coherent inputs and finite weight reuse.
"""
import json,argparse
import numpy as np
from type0_loaded import HERE,NativePair,norms,PHOTON,SOA

def measure(d,X,nchunk,cold=True):
    return np.vstack([d.flow(x,cold=cold)[0] for x in np.array_split(X,nchunk)])

def run(c,iters=3,stepsize=.84):
    d=NativePair(**c);w=d.w
    rng=np.random.default_rng(c.get('seed',552)+922)
    op=w.copy().astype(complex);best=1e99
    history=[];bst=d
    # Orthogonal probing tests all matrix columns in a well-conditioned basis;
    # 1/4 input amplitude lowers self-SHG during static calibration.
    Q=np.linalg.qr(rng.normal(size=(64,64)))[0]
    for j in range(iters+1):
        oo=NativePair(**c,program=op)
        raw=measure(oo,Q*.25,8).T@Q*4
        err=np.sqrt(norms(raw-w)/norms(w))
        history.append(float(err))
        if err<best:bst=oo;best=err
        if j>=iters or err>history[0]*1.3:break
        op+=stepsize*(w-raw)
    d=bst
    tr=rng.uniform(-np.sqrt(3),np.sqrt(3),(5,64))
    _,mean,_=d.flow(tr,train=True)
    result=[]
    for kind in ('dense','ones','aligned_row','weak'):
        store=None;dt=0.;tot=0.;outp=0.;cold=0.;steady=0.;frr=0.;obs=0.;gains=[]
        for j in range(8):
            x=rng.uniform(-np.sqrt(3),np.sqrt(3),(3,64))
            if kind=='ones':x[:]=1.
            elif kind=='aligned_row':x[:]=np.sign(w[0])
            elif kind=='weak':x*=.1
            yt=x@w.T
            y,store,meta=d.flow(x,mean,store,cold=j==0)
            if j==0:cold=meta['pump_source_this_pj'];frr=meta['fresh_pump_source_pj']
            else:steady=meta['pump_source_this_pj']
            dt+=norms(yt-y);tot+=norms(yt);outp+=norms(y);obs+=meta['oob_idler_normalized']*len(x)
            z=np.sum(y*yt.conj(),axis=1)/np.sum(abs(yt)**2,axis=1)
            gains.extend(20*np.log10(abs(z)))
        count=(j+1)*len(x)
        ase=64*(d.g-1)/d.br
        amp=outp/count*d.br*PHOTON*(1-1/d.g)/SOA
        P=(cold+(d.reads-1)*steady)/d.reads
        result.append(dict(name=kind,calls=8,independent_inputs=count,deterministic=np.sqrt(dt/tot),
            expected_modal_rms=np.sqrt((dt+ase*count)/tot),pre_terminal_oob_to_ideal=obs/tot,
            gain_range_db=[float(min(gains)),float(max(gains))],amp_wall_pj=amp,reused_weight_pj=P,
            retained_wall_fj_mac=(P+amp)*1000/4096,fresh_wall_fj_mac=(frr+amp)*1000/4096))
    return dict(config=c,basis_error=history,panels=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('fast','confirm'));a=p.parse_args()
    with (HERE/('type0-compiled-'+a.mode+'.jsonl')).open('w') as out:
        for pitch in (25.,40.,50.):
            for phase in ((0.,.003) if a.mode=='fast' else (.003,)):
                c=dict(pitch=pitch,profile='fit-0',hops=.15,port_db=1.4,db=29.,bright=180000,
                      phase_error=phase,mult=2 if a.mode=='fast' else 4,ns=256 if a.mode=='fast' else 384)
                r=run(c,iters=2);out.write(json.dumps(r)+'\n');out.flush()
