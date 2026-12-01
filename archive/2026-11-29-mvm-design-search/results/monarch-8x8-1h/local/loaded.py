"""One physical 8-by-8 one-shot mixing guide.

Dimensionless, co-moving three-wave dynamics reuse the archive's RK4 kernel.
The cost of the shaped optical pump scales with its entire illuminated duration.
Panel output includes the full complex packet after a finite-skirt optical port,
plus its band-limited SOA noise. Local numbers are not completed 64-by-64 prices.
"""
import ctypes, json, math
from functools import lru_cache
from pathlib import Path
from tempfile import gettempdir
import subprocess
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.optimize import minimize_scalar
from packet_projection import HERE, add_comb, envelope, mask

ROOT=HERE.parents[2]
PHOTON=6.62607015e-34*299792458/1.54e-6*1e12
SOURCE=.25
SOA=.121
TINY=1e-24

@lru_cache(maxsize=1)
def kernel():
    path=Path(gettempdir())/'monarch-8x8-threewave.so'
    source=ROOT/'results/native-dfg-15min/loaded/threewave.c'
    if not path.exists() or path.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(['gcc','-O3','-fPIC','-shared',str(source),'-o',str(path)],check=True)
    lib=ctypes.CDLL(str(path))
    arr=ndpointer(dtype=np.complex128,flags='C_CONTIGUOUS')
    lib.propagate.argtypes=[ctypes.c_long,arr,arr,arr,ctypes.c_int]
    lib.propagate.restype=None
    return lib

def matrix(kind, n, m, rng, scale=1.):
    if kind in ('random','block','null'):
        w=rng.normal(size=(m,n)); w/=np.linalg.norm(w,axis=1,keepdims=True)
        if kind=='null':
            w-=w.mean(axis=-1,keepdims=True)
            w/=np.linalg.norm(w,axis=1,keepdims=True)
    elif kind=='aligned':
        w=np.ones((m,n))/np.sqrt(n)
    elif kind=='orthogonal':
        w=np.linalg.qr(rng.normal(size=(max(m,n),max(m,n))))[0][:m,:n]
    elif kind=='identity':
        w=np.eye(m,n)
    else: raise ValueError(kind)
    if kind=='block': w/=np.sqrt(8)
    return scale*w

def norms(z): return float(np.sum(np.abs(z)**2))
def relative(z,target): return np.sqrt(norms(z-target)/max(norms(target),TINY))

def compile_weights(w,xb,yb,mode,db,trans,ns,iters=8):
    G=10**(db/10)
    if mode=='high-dfg': q=yb[:,None]+xb[None,:]
    elif mode in ('sfg','bs-fwm'): q=yb[:,None]-xb[None,:]
    elif mode=='low-dfg': q=xb[None,:]-yb[:,None]
    else: raise ValueError(mode)
    assert len(np.unique(q))==w.size
    x=add_comb(np.eye(len(xb)),xb,ns)
    target=w.astype(complex)
    c=target.copy(); history=[]
    for run in range(iters+1):
        cmd=c/np.sqrt(G*trans)
        if mode=='low-dfg': cmd=cmd.conj()
        p=add_comb(cmd.ravel(),q.ravel(),ns)
        if mode=='high-dfg':
            coupling=np.sinh(np.abs(p))*np.exp(1j*np.angle(p))
            out=x.conj()*coupling
        else:
            coupling=np.sin(np.abs(p))*np.exp(1j*np.angle(p))
            out=x*(coupling.conj() if mode=='low-dfg' else coupling)
        got=(np.fft.fft(out,axis=1)[:,yb%ns]/ns).T*np.sqrt(G*trans)
        err=relative(got,target);history.append(err)
        if run==0 or err<best[0]:best=(err,p.copy(),cmd.copy())
        if err<1e-11 or err>history[0]*3:break
        c+=.85*(target-got)
    return best[1],best[2],history

def mix(x,w,mode,scale,steps):
    # All fields in sqrt(photon number) times the same coupling constant.
    x=np.ascontiguousarray(x*scale,dtype=complex)
    w=np.broadcast_to(w,x.shape).astype(complex,order='C',copy=True)
    emp=np.zeros_like(x)
    if mode=='high-dfg':
        kernel().propagate(x.size,x,emp,w,steps);out=emp
    elif mode=='sfg':
        kernel().propagate(x.size,x,w,emp,steps);out=-emp
    elif mode=='low-dfg':
        kernel().propagate(x.size,emp,w,x,steps);out=emp
    else: raise ValueError(mode)
    return out/scale,w

def finite_filter(f,yb,skirt,rejection,width,comb_width):
    # A neighboring stopband is only needed outside the allocated contiguous
    # group; coupling architecture can leave extra contiguous guard bins.
    H=mask(f,yb,skirt,width,rejection,family="periodic")
    if comb_width:
        fine_distance=abs((f+.5)%1-.5)
        roll=min(.4,comb_width*.65)
        u=np.clip((fine_distance-(comb_width-roll/2))/roll,0,1)
        H*= (.5+.5*np.cos(np.pi*u))*(1-10**(-rejection/20))+10**(-rejection/20)
    return H

def optical_filter(z,yb,ns,skirt,rejection,width,comb_width):
    # Two blank packets on each end supply a guard for independent train edges.
    block=z.shape[-1];pad=2*block
    v=np.pad(z.ravel(),pad)
    f=np.fft.fftfreq(len(v),1/ns)
    H=finite_filter(f,yb,skirt,rejection,width,comb_width)
    out=np.fft.ifft(np.fft.fft(v)*H)
    tail=norms(out[:pad])+norms(out[-pad:])
    return out[pad:-pad].reshape(z.shape),tail,float(np.mean(H**2)*block)

def amplify(z,ns,pb,photon,db,margin_db=.04):
    # Frantz–Nodvik cumulative pulse saturation and 0.35 interpacket persistence.
    cap=10**(30/10);recovery=.35;sat=30;g=10**(db/10)
    ideal=np.mean(np.sum(abs(z)**2,axis=1)/ns)*pb*photon*g
    gg=np.expm1(ideal/sat)/np.expm1(ideal/g/sat) if ideal else g
    avail=min(np.log(cap),np.log(gg)+recovery/(1-recovery)*(ideal-ideal/g)/sat+margin_db*np.log(10)/10)
    state=min(avail,np.log(gg)+margin_db*np.log(10)/10)
    output=[]; added=[];instant=[]
    for a in z:
        e=abs(a)**2*pb*photon/ns
        c=np.cumsum(e); fn=sat*np.log1p(np.exp(state)*np.expm1(c/sat))
        v=np.diff(fn,prepend=0.)
        inst=np.maximum(1,np.divide(v,e,out=np.full(e.shape,np.exp(state)),where=e>1e-17))
        output.append(a*np.sqrt(inst));instant.append(inst)
        dj=float(fn[-1]-c[-1]);added.append(dj/SOA)
        state=avail+(state-dj/sat-avail)*recovery
    return np.asarray(output),np.asarray(instant),float(np.mean(added)),float(10/np.log(10)*avail)

def evaluate(seed=462,mode='high-dfg',kind='random',n=8,m=8,a=8,b=1,db=29,bright=180000,
             slope=.032,R=96,loss=1.08,signal_db=.0,output_db=1.,periods=2,shape='sine',
             width=.5,skirt=.6,rejection=40.,comb_width=0.,ns=384,calls=24,steps=4,
             second_filter=True,high_load='ordinary',phase_jitter=0.,weight_scale=1.,filter_input=True,
             calibrated=True,return_model=True):
    rng=np.random.default_rng(seed)
    xb=a*np.arange(n);yb=b*np.arange(m);G=10**(db/10)
    w=matrix(kind,n,m,rng,weight_scale)
    ts=10**(-signal_db/10);ti=10**(-output_db/10)
    # Per-photon coupling is set individually from that pump band's slope.
    # Holding this number equal across guide types is a sensitivity.
    pump_photon=(2 if mode=='high-dfg' else 1)*PHOTON
    output_photon=(2 if mode=='sfg' else 1)*PHOTON
    norm=np.sqrt(slope*pump_photon*bright)
    p,cmd,hist=compile_weights(w,xb,yb,mode,db,ts*ti,ns,iters=8 if calibrated else 0)
    nom=np.tile(p,periods)
    g=envelope(ns,periods,shape)
    def input_wave(x):
        return np.tile(add_comb(x,xb,ns),(1,periods))*g*np.sqrt(ts)
    def truth(x):
        yf=x.conj()@w.T if mode=='high-dfg' else x@w.T
        return np.tile(add_comb(yf,yb,ns),(1,periods))*g
    train=rng.uniform(-np.sqrt(3),np.sqrt(3),(12,n))
    _,t_ret=mix(input_wave(train),nom,mode,norm,steps)
    expected=t_ret.mean(axis=0)
    r=10**(-loss/20)
    def source_frac(u):
        return (norms(nom)+(R-1)*norms(nom-u*r*expected))/(R*(1-u*u)*norms(nom))
    if R==1: u=0.
    else:u=minimize_scalar(source_frac,bounds=(0.,.998),method='bounded').x
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(calls,n))
    if high_load=='ones':x[:]=1.;x[1::2]*=-1
    if high_load=='peak':x[:]=np.sign(w[0]);x[1::2]*=-1
    if high_load=='weak':x*=.1
    if high_load=='complex':x=(x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),x.shape))/np.sqrt(2)
    xv=input_wave(x);target=truth(x)
    if return_model:
        outgoing=[];deplete=[]
        store=None
        for index,sig in enumerate(xv):
            if store is None or index%R==0:pin=nom
            else:
                phase=np.exp(1j*rng.normal(0,phase_jitter))
                pin=nom+u*r*(phase*store-expected)
            raw,store=mix(sig,pin,mode,norm,steps)
            deplete.append((norms(pin)-norms(store))/max(norms(pin),TINY))
            outgoing.append(raw)
        raw=np.asarray(outgoing)*np.sqrt(ti)
    else:
        raw,ret=mix(xv,nom,mode,norm,steps);raw*=np.sqrt(ti)
        deplete=1-np.sum(abs(ret)**2,axis=-1)/norms(nom)
    filtargs=(yb,ns,skirt,rejection,width,comb_width)
    if filter_input:
        first,_,_=optical_filter(raw,*filtargs)
    else:first=raw
    clean,gi,aw,bias=amplify(first,ns,bright,output_photon,db)
    if second_filter or not filter_input:
        output,tail,noise_modes=optical_filter(clean,*filtargs)
    else:
        output=clean;tail=0;noise_modes=float(ns*periods)
    # Independent phase-insensitive SOA ASE: E|field error|²=nsp*(G-1)/B per
    # resolved complex mode. Fractional spontaneous DFG background from conjugate
    # signal vacuum is bounded using the spectral average of the undepleted gain.
    # Full-field error includes every passed temporal/frequency mode. Place the
    # final group selector after the SOA to define the physical accepted spectrum.
    expected_ase=noise_modes*float(np.mean(gi-1))/bright
    parametric=(noise_modes*np.mean(np.sinh(np.abs(p))**2)*np.mean(gi)*ti/bright if mode=='high-dfg' else 0.)
    power=norms(target)/(len(target)*ns);det=(norms(output-target)+tail)/(len(target)*ns)
    true_out=np.vdot(target,output)
    # Energies also charge ASE in the admitted bandwidth. Total unfiltered ASE
    # outside the modeled window, DC SOA bias and controls are not charged.
    ase_wall=expected_ase*bright*output_photon/SOA
    fresh=norms(nom)/ns/slope/SOURCE
    retained=fresh*source_frac(u)
    coh_proj=20*np.log10(max(abs(true_out),1e-30)/max(norms(target),TINY))
    return dict(seed=seed,mode=mode,kind=kind,load=high_load,rows=m,cols=n,input_stride=a,output_stride=b,
         slope_per_pj=slope,nom_db=db,bright=bright,periods=periods,shape=shape,filter_half_bins=width,
         rejection_db=rejection,comb_half_bins=comb_width,signal_loss_db=signal_db,output_loss_db=output_db,
         pre_soafilter=filter_input,post_soafilter=second_filter or not filter_input,R=R,return_db=loss,
         coupler_amplitude=float(u),calls=calls,phase_jitter=phase_jitter,ns=ns,steps=steps,
         calibration_history=hist,mean_pump_depletion=float(np.mean(deplete)),max_pump_depletion=float(max(deplete)),
         nominal_raw_to_desired_idler_power=float(norms(target)/max(norms(raw)*G,TINY)),
         deterministic_full_packet_rms=float(np.sqrt(det/max(power,1e-14))),
         deterministic_absolute_per_tooth_rms=float(np.sqrt(det/m)),
         expected_full_packet_rms=float(np.sqrt((det+expected_ase+parametric)/max(power,1e-14))),
         full_packet_abs_per_tooth=float(np.sqrt((det+expected_ase+parametric)/m)),
         projected_gain_db=float(coh_proj),desired_mean_packet_units=power,noise_modes=noise_modes,
         expected_ase_normalized_energy=expected_ase,expected_dfg_spont_normalized_energy=parametric,
         unsat_available_db=bias,fresh_weight_wall_pj=fresh,pump_wall_pj=retained,
         coherent_amp_wall_pj=aw,accepted_ase_amp_wall_pj=ase_wall,
         total_fresh_fj_local_mac=(fresh+aw+ase_wall)*1000/(m*n),
         total_reused_fj_local_mac=(retained+aw+ase_wall)*1000/(m*n),returned_packet_source_ratio=retained/fresh)

if __name__=='__main__':
    print(json.dumps(evaluate(),indent=2))
