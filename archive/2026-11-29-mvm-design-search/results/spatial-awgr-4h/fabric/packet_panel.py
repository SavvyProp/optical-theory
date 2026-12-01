"""Independent native-packet replay through finite AWGRs and weak full DFG products.

No small-signal temporal mode projection is allowed between the two stages.
Report route and wrapper penalties separately from full nonlinear/electrical
energy, which requires a gain/noise/depletion experiment.
"""
import argparse,json
from math import ceil
from pathlib import Path
import numpy as np
from routed_compiler import (Fabric,SpectralRouter,compile_masks,geometry,evaluate,perturb)
from router import apply_packet,Router


def render(x,fab,n):
    m,s=fab.m,fab.stride
    f=geometry(m,s)[0]
    x=np.asarray(x).reshape(-1,m*m)
    if fab.native=='local':
        v=np.repeat(np.eye(m),m,axis=1)
    else:
        v=fab.output_map(f)
        v=v/np.linalg.norm(v,axis=0,keepdims=True)
    bins=np.zeros((len(x),m,n),complex)
    for q in range(m):
        bins[:,q,(f-s*q)%n] = x*v[q]
    return n*np.fft.ifft(bins,axis=2)


def edge_gate(x,edge_ps,pitch):
    if not edge_ps:return x
    bins=x.shape[-1]
    t=(np.arange(bins)+.5)/bins
    dist=np.minimum(t,1-t)
    frac=np.clip(dist/(edge_ps*pitch/1000),0,1)
    return x*np.sin(frac*np.pi/2)


def finite_in(x,fab,wrapper,edge,pitch):
    if wrapper=='circular':
        m=fab.m;n=x.shape[2]
        t=np.arange(n)/n
        fshift=np.exp(2j*np.pi*fab.stride*np.arange(m)[:,None]*t)
        raw=np.empty_like(x)
        raw[:,(-fab.stride*np.arange(m))%m]=x*fshift
        a=fab.inlet
        if a.flat or a.arm_loss_db:
            raise ValueError('Circular commutator panel uses a delay-only fine input router.')
        r=Router(m,loss_db=a.loss_db,arm_phase=a.arm_phase,arm_delay_error_periods=a.delay_fraction_error)
        return np.stack([apply_packet(z,r,wrapper='circular',edge_ps=edge,pitch_ghz=pitch) for z in raw])
    w='causal' if wrapper=='direct' else wrapper
    return edge_gate(fab.raw_ingress(x,wrapper=w)[:,:,:x.shape[2]],edge,pitch)


def terminal(x,fab,wrapper,edge,pitch):
    w='causal' if wrapper=='direct' else wrapper
    z=fab.raw_egress(x,wrapper=w)
    return edge_gate(z[:,:,:x.shape[2]],edge,pitch)


def pass_one(raw,w,cal,act,inwrap,outwrap,edge,pitch,masks=None):
    m,s=cal.m,cal.stride
    n=raw.shape[-1]
    packet=finite_in(raw,act,inwrap,edge,pitch)
    u,h=compile_masks(w,cal) if masks is None else masks
    # Normalized weights enforce the reference native optical gain. An
    # equivalent amplifier setting would trade pump and output restoration.
    penalty=2.**((int(inwrap=='duplicate')+int(outwrap=='duplicate'))/2)
    bins=np.zeros((m,m,n),complex)
    for q in range(m):
        bins[q,:,(u-s*q)%n]=h[:,q,:]*penalty
    pumps=n*np.fft.ifft(bins,axis=2)
    idler=np.einsum('bct,qct->bqt',packet.conj(),pumps,optimize=True)
    y=terminal(idler,act,outwrap,edge,pitch)
    return y,dict(squared_mask_norm=float(np.linalg.norm(h)**2*penalty**2/np.linalg.norm(w)**2),
                  input_norm=float(np.linalg.norm(packet)**2/np.linalg.norm(raw)**2),
                  raw_idler_norm=float(np.linalg.norm(idler)**2/np.linalg.norm(raw)**2))


def score(got,ref):
    v=got.shape[0];y=got.reshape(v,-1);x=ref.reshape(v,-1)
    norm=np.sum(abs(x)**2,axis=1)
    error=np.sum(abs(y-x)**2,axis=1)
    gain=np.sum((x.conj()*y).real,axis=1)/norm
    return dict(field_rms=float(np.sqrt(error.sum()/norm.sum())),
                worst_vector_field_rms=float(np.sqrt(np.max(error/norm))),
                min_projected_gain_db=float(20*np.log10(max(1e-15,gain.min()))))


def run(fab,seed, *, actual=None,pitch=25.,inwrap='duplicate',outwrap='duplicate',edge=.0,
        n=1024,inputs=12,pressure='dense',suffix=None):
    rng=np.random.default_rng(seed)
    m,s=fab.m,fab.stride;dim=m*m
    if 3*(m-1)*(s+1)+s*(m-1)>n/2:
        raise ValueError('Use a larger full-packet frequency chart.')
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),size=(inputs,dim))
    w=rng.normal(size=(2,dim,dim));w/=np.linalg.norm(w,axis=2,keepdims=True)
    if pressure=='householder':
        v=np.ones(dim)/np.sqrt(dim);w[0]=np.eye(dim)-2*np.outer(v,v);x[0]=1
    if pressure=='diagonal':w[0]=np.eye(dim)
    raw=render(x,fab,n)
    y,a=pass_one(raw,w[0],fab,actual or fab,inwrap,outwrap,edge,pitch)
    z,b=pass_one(y,w[1],fab,actual or fab,inwrap,outwrap,edge,pitch)
    first=x@w[0].T
    return dict(m=m,s=s,seed=seed,native=fab.native,flat=fab.demux.flat,pitch=pitch,
                inwrap=inwrap,outwrap=outwrap,edge_ps=edge,n=n,inputs=inputs,case=pressure,
                first=score(y,render(first,fab,n)),second=score(z,render(first@w[1].T,fab,n)),
                mask_norm=[a['squared_mask_norm'],b['squared_mask_norm']],
                inlet_power=[a['input_norm'],b['input_norm']],raw_idler_norm=a['raw_idler_norm'],tag=suffix)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    rows=[]
    with args.output.open('w') as f:
        for m,s in [(4,5),(4,9),(8,9),(8,13),(8,17)]:
            for native in ['local','matched']:
                for flat in [False,True]:
                    fab=Fabric(s,SpectralRouter(m),SpectralRouter(m),SpectralRouter(m,flat=flat),native)
                    for inwrap,outwrap,edge in [('periodic','periodic',0.),('direct','direct',0.),
                        ('duplicate','duplicate',0.),('circular','duplicate',1.5),('duplicate','duplicate',1.5),
                        ('duplicate','duplicate',5.),('duplicate','direct',0.)]:
                        for pressure in ('dense','householder'):
                            q=run(fab,54711,pitch=25.,inwrap=inwrap,outwrap=outwrap,edge=edge,
                                  n=2048,inputs=5,pressure=pressure)
                            f.write(json.dumps(q,allow_nan=False)+'\n');f.flush();rows.append(q)
    print(len(rows),'finite two-stage routing panels')


if __name__=='__main__':main()
