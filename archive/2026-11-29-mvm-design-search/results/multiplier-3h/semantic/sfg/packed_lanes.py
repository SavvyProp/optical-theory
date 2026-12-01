"""Simultaneous separated SFG convolution bands in one physical guide.

A single pump beam carries L disjoint programs. The time-domain three-wave
solver retains cross-band backconversion into undesired data/idler frequencies.
"""
import argparse,json
from math import sqrt,pi
import numpy as np
from scipy.special import erf
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,COUPLING,SOA,PUMP_PHOTON_FJ,sampled_noise
from wrapped_sfg import select_gate
from grouped_circular_stress import depleted,to_time
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def schedule(w,k,lanes,slope,g,loss=.2,spacing=2):
    n=len(w);ix=np.arange(n)
    ds=w[(ix[:,None]+ix)%n,ix]
    waves=np.fft.ifft(ds,axis=1).T*np.exp(2j*pi/n*np.outer(ix,ix))
    groups=np.array_split(ix,k*lanes)
    banks=[]
    for bank in range(k):
        subsets=groups[bank*lanes:(bank+1)*lanes];length=max(map(len,subsets))
        offsets=np.arange(lanes)*spacing*n
        pulses=np.zeros((length,offsets[-1]+n),complex);ends=[]
        for off,sub in zip(offsets,subsets):
            ends.append(sub[-1]);start=length-len(sub)
            slots=start+np.arange(len(sub));remain=length-1-slots
            factor=10**((.4*slots+(.5+loss)*remain)/20)
            pulses[slots,off:off+n]=waves[sub]*factor[:,None]*(sqrt(2*lanes)*k/(sqrt(g*slope)*COUPLING))
        banks.append((pulses,offsets,ends))
    return banks

def tap_guard(field,h,up,edge,jitter,taploss):
    if h==0:return field
    ns=field.shape[-1];t=(np.arange(ns)+.5)*40/ns
    width=h*up*40/ns
    if edge==0:
        shape=((t-jitter)%40<width).astype(float)
    else:
        sigma=edge/2.563
        shape=sum(.5*(erf((t-jitter-i*40)/(sqrt(2)*sigma))-erf((t-jitter-i*40-width)/(sqrt(2)*sigma))) for i in [-1,0,1])
    a=pi/4*shape
    return np.concatenate((field*np.cos(a),field[:,:h*up]*np.sin(a[:h*up])),axis=1)*10**(-taploss/20)

def work(program,x,slope,g,up,loss=.2,edge=.3,model='depleted',filter_data=False,jitter=0.,return_diagnostics=False,guard=None,taploss=0.,device=None,terminal_weights=None,port_photons=PORT_PHOTONS):
    n=x.shape[-1];k=len(program);lanes=len(program[0][1]);ns=n*up
    if ns<=int(program[0][1][-1]+2*n):raise ValueError('Insufficient samples for occupied idler bands')
    combo=np.zeros((len(x),2*n-1),complex)
    d0=to_time(x,ns)*sqrt(port_photons/k)
    phi=np.exp(2j*pi*np.arange(2*n-1)/n);gate=select_gate(n,up,edge,jitter)
    if guard is not None:
        taps=round(guard*(max(len(p) for p,_,_ in program)-1))
        d0=tap_guard(d0,taps,up,edge,jitter,taploss)
    deviations=[];opt=0.
    for seq,offsets,ends in program:
        dat=d0.copy();idl=np.zeros_like(dat)
        for t,tones in enumerate(seq):
            q=to_time(tones,ns)
            if guard is not None:q=np.concatenate((q,q[:taps*up]))
            opt+=np.sum(abs(q)**2)/ns*PUMP_PHOTON_FJ/1000
            if device is not None:
                dat,idl=device(dat,q,idl,slope,model)
            elif model=='depleted':
                dat,idl=depleted(dat,q,idl,slope,12)
            elif model=='rotation':
                a=COUPLING*sqrt(slope)*abs(q);v=COUPLING*sqrt(slope)*q*np.sinc(a/pi)
                dat,idl=dat*np.cos(a)-v.conj()*idl,dat*v+idl*np.cos(a)
            else:
                idl+=COUPLING*sqrt(slope)*dat*q
            if t+1<len(seq):
                dat*=10**(-.4/20)
                if guard is None:idl=np.roll(idl*gate,-up,axis=1)
                else:idl=np.pad(idl[:,up:],((0,0),(0,up)))
                idl*=10**(-(.5+loss)/20)
                if filter_data:
                    fs=np.fft.fft(dat,axis=1);fs[:,n:]=0;dat=np.fft.ifft(fs,axis=1)
        if return_diagnostics:
            ds=np.fft.fft(dat,axis=1);ss=np.sum(abs(ds)**2)
            deviations.append(1-np.sum(abs(ds[:,:n])**2)/ss)
        raw=np.fft.fft(idl[:,:ns],axis=1)/ns
        for lane,(off,end) in enumerate(zip(offsets,ends)):
            band=raw[:,off:off+2*n-1]
            if terminal_weights is not None:
                factors=np.concatenate((np.full(n,terminal_weights[2*lane]),np.full(n-1,terminal_weights[2*lane+1])))
                band=band*factors
            combo+=band*phi[None,:]**(-end)/sqrt(k*lanes)
    y=combo[:,:n].copy();y[:,:-1]+=combo[:,n:]
    return y*sqrt(g/(2*port_photons)),opt,deviations

def solve(w,k,lanes,slope,g,loss,edge,up,steps,filter_data=False,spacing=2,guard=None,taploss=0.,device=None,terminal_weights=None,port_photons=PORT_PHOTONS):
    n=len(w);eye=np.eye(n);best=np.inf;hist=[];b=w.astype(complex).copy()
    for j in range(steps+1):
        p=schedule(b,k,lanes,slope,g,loss,spacing)
        a=work(p,eye,slope,g,up,loss,edge,'rotation',filter_data,guard=guard,taploss=taploss,device=device,terminal_weights=terminal_weights)[0].T
        e=relative(a,w);hist.append(e)
        if e<best:best=e;win=p
        if e<1e-6 or e>2*best:break
        b=b+.85*(w-a)
    return win,hist

def example(n,k,lanes,db,seed,up=16,cols=12,loss=.2,edge=.3,steps=10,filter_data=False,spacing=2,profile='dense',jitter=0.,guard=None,taploss=0.):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    ds=rng.normal(size=(2,n,n));ds/=np.linalg.norm(ds,axis=2,keepdims=True)
    if profile=='complex':
        ds=ds+1j*rng.normal(size=(2,n,n))/sqrt(n);ds/=np.linalg.norm(ds,axis=2,keepdims=True)
    if profile=='correlated':
        ds=ds*.3+ds[:,:1,:]*.7;ds/=np.linalg.norm(ds,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));slope=4.;g=10**(db/10);t=x@ds[0].T;z=t@ds[1].T
    p,h=solve(ds[0],k,lanes,slope,g,loss,edge,up,steps,filter_data,spacing,guard,taploss)
    q,h2=solve(ds[1],k,lanes,slope,g,loss,edge,up,steps,filter_data,spacing,guard,taploss)
    y,opt,leaks=work(p,x,slope,g,up,loss,edge,'depleted',filter_data,jitter,True,guard,taploss)
    qz=work(q,y,slope,g,up,loss,edge,'depleted',filter_data,jitter,guard=guard,taploss=taploss)[0]
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]))
    yn=y+sampled_noise(nr,y.shape,g)
    zn=work(q,yn,slope,g,up,loss,edge,'depleted',filter_data,jitter,guard=guard,taploss=taploss)[0]+sampled_noise(nr,y.shape,g)
    am=n*PORT_PHOTONS*PHOTON_PJ*(1-1/g)/SOA
    cost=evaluate((MVMCall(i,n*n,am,(PumpRead('W',0,opt,.99),)) for i in range(17)),{'W':ReturnPath(.8)})
    visits=sum(len(a) for a,_,_ in p);c=((lanes-1)*spacing+1)*n
    return dict(width=n,branches=k,lanes=lanes,db=db,seed=seed,profile=profile,edge_ps=edge,
                partial_guard_fraction=guard,input_tap_loss_db=taploss,jitter_ps=jitter,data_hop_filter=filter_data,spacing_multiple=spacing,columns=cols,up=up,outer=steps,
                basis=[min(h),min(h2)],single_deterministic=relative(y,t),pair_deterministic=relative(qz,z),
                single_expected=np.sqrt((np.sum(abs(y-t)**2)+(g-1)/PORT_PHOTONS*y.size)/np.sum(abs(t)**2)),pair_noisy=relative(zn,z),
                fresh_fj=cost['fresh_wall_fj_per_mac'],same17_fj=cost['wall_fj_per_mac'],delivered_pump_pj=opt,amp_wall_pj=am,
                useful_macs=n*n,total_visits=visits,useful_macs_per_visit=n*n/visits,compute_guides=k,active_pump_teeth=n*lanes,
                pump_span_bins=c,pump_span_thz=(c-1)*.025,idler_span_bins=c+n-1,kept_idler_teeth=(2*n-1)*lanes,
                data_out_of_band_fraction=leaks,switch_transitions=(4*(visits-k) if guard is None else 4*int(guard>0)))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--widths',nargs='+',type=int,default=[16,24,48,64])
    a.add_argument('--branches',nargs='+',type=int,default=[1,2,3]);a.add_argument('--lanes',nargs='+',type=int,default=[2,3])
    a.add_argument('--gain',nargs='+',type=float,default=[20,22,24]);a.add_argument('--seed',type=int,default=261126)
    a.add_argument('--up',type=int,default=16);a.add_argument('--edge',type=float,default=.3);a.add_argument('--iters',type=int,default=10);a.add_argument('--filter-data',action='store_true')
    z=a.parse_args()
    for n in z.widths:
        for k in z.branches:
            for l in z.lanes:
                for g in z.gain:
                    print(json.dumps(example(n,k,l,g,z.seed,z.up,edge=z.edge,steps=z.iters,filter_data=z.filter_data),allow_nan=False),flush=True)
