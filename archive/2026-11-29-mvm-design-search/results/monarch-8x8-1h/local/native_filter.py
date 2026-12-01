"""Entire 64-coordinate guarded native port under finite optical demux/mux.

A lossless ideal time/spatial commutator and linear undepleted local DFG are
granted. Each modulator sees its actual input-demultiplexer field, including
neighboring residue leakage. The final field includes every generated idler.
Fits/checks use complete waveforms at the same native port. The kernel can use
a physical unitary finite-delay cyclic DFT, or a sensitivity for a flat AWGR.
"""
import argparse,json
from pathlib import Path
import numpy as np
from packet_projection import HERE,envelope,mask,add_comb

def rows(program,rng):
    if program=='dense':
        w=rng.normal(size=(64,64));w/=np.linalg.norm(w,axis=-1,keepdims=True)
    elif program=='orthogonal':
        w=np.linalg.qr(rng.normal(size=(64,64)))[0]
    elif program=='identity':w=np.eye(64)
    elif program=='aligned':w=np.ones((64,64))/8
    elif program=='null':
        w=rng.normal(size=(64,64));w-=w.mean(axis=1,keepdims=True);w/=np.linalg.norm(w,axis=1,keepdims=True)
    else:raise ValueError(program)
    return w

def dft_transfer(f,h,p):
    # Common physical delay has been removed; sign at each tooth remains in
    # the weight compiler. This is the exact h-tap lossless 1-by-h DFT sorter.
    x=(f-p)/h
    den=np.sin(np.pi*x)
    H=np.divide(np.sin(np.pi*h*x),h*den,out=np.zeros_like(x),where=abs(den)>1e-10)
    at=abs(den)<1e-10
    H[at]=np.cos(np.pi*h*x[at])/np.cos(np.pi*x[at])
    return H

def flat_demux(f,h,p,width,roll,stop):
    d=abs((f-p+h/2)%h-h/2)
    t=np.clip((d-width+roll/2)/roll,0,1)
    return stop+(1-stop)*(.5+.5*np.cos(np.pi*t))

def calc(seed=7001,h=8,d=1,periods=2,shape='sine',kind='dense',sorter='flat',nvec=5,ns=768,
         width=.5,roll=.6,stop_db=40.,do_input=True,do_output=True,load='ordinary',out_guard=.46,spacing=25):
    n=8;N=n*n
    rng=np.random.default_rng(seed);w=rows(kind,rng)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(nvec,N))
    if load=='ones':
        x[:]=1;x[1::2]*=-1
    if load=='weak':x*=.1
    target=x@w.T
    u=((h*np.arange(n)[:,None]+np.arange(n))*d).ravel()
    g=envelope(ns,periods,shape)
    def frames(v,freq):
        return (np.tile(add_comb(v,freq,ns),(1,periods))*g).ravel()
    native=frames(x,u)
    truth=frames(target,u)
    block=ns*periods;pad=2*block
    native=np.pad(native,pad);truth=np.pad(truth,pad)
    L=len(native);fr=np.fft.fftfreq(L,1/ns);F=np.fft.fft(native)
    physical=np.arange(n)
    stop=10**(-stop_db/20)
    if sorter=='flat':
        hin=np.stack([flat_demux(fr/d,h,p,width,roll,stop) for p in physical])
        factor=lambda z:np.maximum(1,np.sqrt(np.sum(abs(z)**2,axis=0)))
        hin/=factor(hin)
        native_at=np.stack([flat_demux(u/d,h,p,width,roll,stop) for p in physical])
        native_at/=factor(native_at)
    elif sorter=='dft':
        hin=np.stack([dft_transfer(fr/d,h,p) for p in physical])
        native_at=np.stack([dft_transfer(u/d,h,p) for p in physical])
    else:raise ValueError(sorter)
    channels=[];inc=0.
    for p in physical:
        ix=np.arange(n)*n+p
        ideal=np.pad(frames(x[:,ix],u[ix]),pad)
        if do_input:
            lane=np.fft.ifft(F*hin[p])
            # Compare after the native left-inverse gauge used in every mask.
            probe=np.pad(frames(x[:,ix]*native_at[p,ix],u[ix]),pad)
            inc+=np.sum(abs(lane-probe)**2)
        else:lane=ideal
        channels.append(lane)
    source_error=np.sqrt(inc/max(np.sum(abs(native)**2),1e-20))
    out=[]
    for i in physical:
        dest=np.arange(i*n,(i+1)*n)
        grp=np.zeros(L,complex)
        for p in physical:
            src=np.arange(n)*n+p
            q=u[dest,None]+u[None,src]
            ww=w[np.ix_(dest,src)].copy()
            if do_input:ww/=native_at[p,src][None,:]
            pw=add_comb(ww.ravel(),q.ravel(),ns)
            grp+=np.tile(pw,L//ns)*channels[p].conj()
        out.append(grp)
    if do_output:
        masks=[]
        for i in physical:
            # A contiguous group selector can span the empty inter-tooth
            # frequencies when physical pitch d>1. Force a contiguous aperture.
            edge_lo=u[i*n]/d;edge_hi=u[i*n+n-1]/d
            dist=np.maximum(np.maximum(edge_lo-fr/d,fr/d-edge_hi),0)
            wout=.5+(h-8)*out_guard
            xx=np.clip((dist-wout+roll/2)/roll,0,1)
            masks.append(stop+(1-stop)*(.5+.5*np.cos(np.pi*xx)))
        masks=np.stack(masks);masks/=np.maximum(1.,np.sqrt(np.sum(abs(masks)**2,axis=0)))
        joined=np.fft.ifft(np.sum(np.fft.fft(out,axis=-1)*masks,axis=0))
    else:joined=np.sum(out,axis=0)
    v=np.sum(abs(truth)**2)/ns/nvec
    diff=np.sum(abs(joined-truth)**2)/ns/nvec
    sc=np.vdot(truth,joined)/max(np.vdot(truth,truth).real,1e-25)
    return dict(seed=seed,h=h,d=d,source_occupied=64,native_span_thz=float(np.ptp(u)*spacing/1000),
        local_pump_span_thz=float((7*h+7)*d*spacing/1000),total_pump_union_span_thz=float(np.ptp(u)*2*spacing/1000),
        periods=periods,shape=shape,kind=kind,load=load,sorter=sorter,ns=ns,nvec=nvec,base_grid_ghz=spacing,
        native_intracluster_ghz=d*spacing,sorter_enabled=do_input,mux_enabled=do_output,sorter_half_width=width,
        sorter_roll=roll,stopband_db=stop_db,demux_error_on_native_input=float(source_error),
        whole_packet_rms=float(np.sqrt(diff/max(v,1e-14))),absolute_field_rms_per_coordinate=float(np.sqrt(diff/N)),
        projected_gain_db=float(20*np.log10(max(abs(sc),1e-18))),mean_commanded_energy_units=float(v))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--more',action='store_true');args=ap.parse_args()
    name='native-refined.jsonl' if args.more else 'native.jsonl'
    with (HERE/name).open('w') as file:
        for seed in ((1938,9283) if args.more else (7001,)):
            for periods in (1,2,3,4,6):
                for h,d in ((8,1),(12,1),(16,1),(8,2),(16,2)):
                    for shape in ('sine','hann') if args.more else ('sine',):
                        for sorter in ('dft','flat'):
                            for kind,load in (('dense','ordinary'),('identity','ordinary'),('aligned','ones')):
                                row=calc(seed,h,d,periods,shape,kind,sorter,load=load,ns=1024)
                                file.write(json.dumps(row)+'\n')
                            file.flush()
