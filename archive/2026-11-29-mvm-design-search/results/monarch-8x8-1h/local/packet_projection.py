"""Physical linear group selection for back-to-back finite optical packets.

Frequency is in comb spacings and time in inverse spacings. The main diagnostic
compares the *complete unwindowed complex output over all samples* with the
expected optical packet. It does not strip the imaginary quadrature or project
the output onto the target tooth basis.
"""
import argparse, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def envelope(ns, periods, shape):
    u=(np.arange(ns*periods)+.5)/(ns*periods)
    if shape=="rect":
        g=np.ones(len(u))
    elif shape=="sine":
        g=np.sin(np.pi*u)
    elif shape=="hann":
        g=np.sin(np.pi*u)**2
    elif shape=="flat50":
        g=np.ones(len(u))
        taper=np.minimum(u,1-u)<.25
        g[taper]=np.sin(2*np.pi*np.minimum(u[taper],1-u[taper]))**2
    else:
        raise ValueError(shape)
    # Same encoded packet energy as a one-comb-period rectangular pulse.
    return g/np.sqrt(np.sum(g**2)/ns)

def mask(f, bins, transition, width, rejection, family="clip"):
    if np.diff(bins)[0]==1 or family=="clip":
        distances=np.min(abs(f[:,None]-bins[None,:]),axis=1)
        if np.diff(bins)[0]==1:
            distances=np.maximum(np.maximum(bins[0]-f,f-bins[-1]),0)
    else:
        pitch=np.diff(bins)[0]
        distances=abs((f-bins[0]+pitch/2)%pitch-pitch/2)
    x=np.clip((distances-(width-transition/2))/transition,0,1)
    floor=10**(-rejection/20)
    return floor+(1-floor)*(.5+.5*np.cos(np.pi*x))

def add_comb(amps, offsets, ns):
    a=np.zeros((*amps.shape[:-1],ns),complex)
    a[...,offsets%ns]=amps
    return np.fft.ifft(a,axis=-1)*ns

def test(seed, a, b, periods, shape, rejection, spacing, nvec=20, ns=256, transition=.6, width=.5, aligned=False, gap=0, n=8, m=8):
    xbins=a*np.arange(n)
    ybins=b*np.arange(m)
    q=ybins[:,None]+xbins[None,:]
    if len(np.unique(q))!=n*m: raise ValueError("colliding addresses")
    rng=np.random.default_rng(seed)
    w=rng.normal(size=(m,n))
    w/=np.linalg.norm(w,axis=1,keepdims=True)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(nvec,n))
    if aligned:
        w[:]=1/np.sqrt(n)
        x=np.tile(np.ones(n),(nvec,1)); x[1::2]*=-1
    wcomb=add_comb(w.ravel(),q.ravel(),ns)
    signal=add_comb(x,xbins,ns)
    raw=wcomb*signal.conj()
    y=add_comb(x@w.T,ybins,ns)
    g=envelope(ns,periods,shape)
    def pulses(f):
        block=np.tile(f,(1,periods))*g
        if gap: block=np.pad(block,((0,0),(0,ns*gap)))
        return block.ravel()
    desired=pulses(y)
    incoming=pulses(raw)
    # Two blank slots on both ends; retain full impulse tails in the cost.
    pad=ns*(periods+gap)*2
    desired=np.pad(desired,pad)
    incoming=np.pad(incoming,pad)
    fr=np.fft.fftfreq(len(incoming),1/ns)
    H=mask(fr,ybins,transition,width,rejection,family="periodic")
    out=np.fft.ifft(np.fft.fft(incoming)*H)
    error=np.linalg.norm(out-desired)/np.linalg.norm(desired)
    proj=np.vdot(desired,out)/np.vdot(desired,desired)
    energy_raw=np.vdot(incoming,incoming).real; energy_target=np.vdot(desired,desired).real
    power_row=lambda grid: np.sum(abs(grid)**2,axis=-1)
    inblock=out[pad:-pad].reshape(nvec,-1)
    dblock=desired[pad:-pad].reshape(nvec,-1)
    local_error=np.sqrt(power_row(inblock-dblock)/np.maximum(power_row(dblock),1e-30))
    return dict(seed=seed,columns=n,rows=m,input_stride=a,output_stride=b,pump_tones=len(np.unique(q)),pump_span_bins=int(np.ptp(q)),
        delta_ghz=spacing,periods=periods,pump_on_ps=1000/spacing*periods,extra_blank_periods=gap,
        shape=shape,filter_rejection_db=rejection,roll_bins=transition,half_width_bins=width,aligned=aligned,
        full_packet_rms=float(error),max_packet_rms=float(max(local_error)),
        projected_gain_db=float(20*np.log10(abs(proj))),useful_to_raw_power=float(energy_target/energy_raw),
        after_train_tail_fraction=float((np.linalg.norm(out[-pad:])**2+np.linalg.norm(out[:pad])**2)/np.linalg.norm(out)**2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='packet.jsonl')
    p=ap.parse_args()
    with (HERE/p.out).open('w') as dst:
        for seed in (462,8009):
            for a,b in ((8,1),(1,9),(9,1),(9,11),(11,9)):
                for periods in (1,2,3,4,6,8):
                    for shape in ("rect","sine","hann","flat50"):
                        for reject in (30,40,60):
                            for aligned in (False, True):
                                row=test(seed,a,b,periods,shape,reject,25,ns=384,nvec=10,aligned=aligned)
                                dst.write(json.dumps(row)+'\n')
                    dst.flush()
if __name__=="__main__": main()
