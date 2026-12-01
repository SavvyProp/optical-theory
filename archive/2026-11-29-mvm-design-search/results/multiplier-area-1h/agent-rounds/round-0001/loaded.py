"""Finite-packet, depleted converter screen of the folded branch schedule."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/cadmium/projects/optical-theory')
sys.path.insert(0,str(ROOT/'results/multiplier-3h/post-window-width'))
from fourier64_register import field_windows
from ordinary_diagonals import layout
from nonlinear_compiler import iterate
from inverse_program import COUPLING, PHOTON_PJ, PUMP_PHOTON_FJ
from grouped_circular_stress import to_time, depleted
from packed_lanes import tap_guard
from cascade_gain import calibration_gain

N, K, H, UP = 64, 8, 8, 12
NS=N*UP
BRIGHT=200000.
SLOPE=4.
ETA=.756
GATE_DB=.03
ER=40.
TH=np.sqrt(1-10**(-ER/10))*10**(-GATE_DB/20)
IX=np.arange(N)+N-1
END=np.arange(H-1,N,H)
WINDOWS=field_windows(1.5,GATE_DB,ER,samples=NS)
PHASE=np.exp(-2j*np.pi*np.outer(END,IX)/N)
# Extra insertion beyond register wrap MZIs and the compute gates:
# six binary-delay selectors, two serial MZIs first/last transit, guard
# acceptance, calibrated filters + access. Guard-copy loss is in tap_guard.
EXTRA_DB=6*.03+2*.03+.03+.60
EXTRA=10**(-EXTRA_DB/20)
IN=10**(-.35*np.arange(K)/20)
OUT=10**(-.65*np.arange(K)[::-1]/20)

def mask_program(mat, db):
    gain=10**(db/10)*ETA*(TH**(2*H)*EXTRA)**2
    return [(seq/(IN[b]*OUT[b]),end) for b,(seq,end) in
            enumerate(layout(mat,K,1,gain,SLOPE))]

def sfg(program, x, strong):
    base=tap_guard(to_time(x,NS)*np.sqrt(BRIGHT/K),H-1,UP,1.5,0.,.3)
    raw=np.zeros_like(x,dtype=complex)
    pump_energy=0.
    for b,(seq,ends) in enumerate(program):
        data=TH*IN[b]*base
        idler=np.zeros_like(base)
        for m,tones in enumerate(seq):
            q=to_time(tones,NS)
            q=np.r_[q,q[:(H-1)*UP]]
            pump_energy+=np.vdot(q,q).real/NS*PUMP_PHOTON_FJ/1000
            if strong:
                data,idler=depleted(data,q,idler,SLOPE,12)
            else:
                angle=COUPLING*np.sqrt(SLOPE)*abs(q)
                cross=COUPLING*np.sqrt(SLOPE)*q*np.sinc(angle/np.pi)
                co=np.cos(angle)
                data,idler=co*data-cross.conj()*idler,cross*data+co*idler
            if m+1<H:
                data*=TH**2*10**(-.4/20)
                idler=np.pad(idler[:,UP:],((0,0),(0,UP)))*TH**2*10**(-.5/20)
        field=TH*idler[:,:NS]*WINDOWS[b]
        raw+=np.fft.fft(field,axis=-1)[:,IX]/NS*PHASE[b]*OUT[b]/np.sqrt(K)
    return raw*EXTRA,pump_energy

def terminal(raw):
    angle=np.arcsin(np.sqrt(ETA))
    tone=-angle/(COUPLING*np.sqrt(SLOPE))
    cur=to_time(raw,NS)
    acc,_=depleted(np.zeros_like(cur),tone,cur,SLOPE,12)
    return np.fft.fft(acc,axis=1)[:,:N]/NS/np.sqrt(BRIGHT),tone*tone*PUMP_PHOTON_FJ/1000

def run(seed,db,margin,ncol=13,profile='signed',stages_cache=None):
    rng=np.random.default_rng(seed)
    wpair=rng.normal(size=(2,N,N))
    wpair/=np.linalg.norm(wpair,axis=2,keepdims=True)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(ncol,N))
    if profile=='iq':
        x=(x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),x.shape))/np.sqrt(2)
    z=x.copy()
    noise=np.random.default_rng(seed+324)
    train=np.random.default_rng(seed+742)
    info=[]
    for b,w in enumerate(wpair):
        def response(a):
            raw,_=sfg(mask_program(a,db),np.eye(N),False)
            return (raw*np.sqrt(10**(db/10)*ETA/BRIGHT)).T
        if stages_cache is not None and b in stages_cache:
            prog,hist=stages_cache[b]
        else:
            v,hist,_=iterate(w.astype(complex),w,response,12,4)
            prog=mask_program(v,db)
            if stages_cache is not None:
                stages_cache[b]=(prog,hist)
        def before(x):
            raw,wp=sfg(prog,x,True)
            pre,rp=terminal(raw)
            return pre,wp,rp
        cal=train.uniform(-np.sqrt(3),np.sqrt(3),(8,N))
        pre,_,_=before(cal)
        bias,_,factory=calibration_gain(N,10**(db/10),BRIGHT,30.,30.,.35,3.01,
            pre[:,None,:],(cal@w.T)[:,None,:],.03)
        amp=factory(bias+margin)
        pre,wp,rp=before(z)
        local=z@w.T
        clean=[];noisy=[];draws=[]
        for col in pre:
            a,c,e,*_=amp.step(col[None,:],noise)
            clean.append(a[0]);noisy.append(c[0]);draws.append(e)
        z=np.array(noisy)
        coef=np.sum(np.array(clean)*local.conj(),axis=1)/np.sum(abs(local)**2,axis=1)
        info.append(dict(fit_best=min(hist),loaded_projected_db=(20*np.log10(abs(coef))).tolist(),
             phase_deg=np.angle(coef,deg=True).tolist(),pump_optical_pJ=wp,read_optical_pJ=rp,
             amp_wall_pJ=draws,calibration_bias_db=bias+margin,small_signal_gain_cap_db=30,
             noisy_single_field_rms=float(np.linalg.norm(z-local)/np.linalg.norm(local)),
             port_photons_unit=BRIGHT))
    target=x@wpair[0].T@wpair[1].T
    out=[]
    for start,B in [(0,1),(1,4),(5,ncol-5)]:
        s=slice(start,start+B)
        rr=[]
        for a in info:
            wall=(a['pump_optical_pJ']+a['read_optical_pJ'])/.25+np.mean(a['amp_wall_pJ'][s])
            rr.append(dict(pump_pJ=a['pump_optical_pJ'],read_pJ=a['read_optical_pJ'],
                      amp_pJ=np.mean(a['amp_wall_pJ'][s]),wall_partial_pJ_per_vector=wall,
                      wall_partial_fJ_MAC=wall*1000/N**2,minimum_gain_db=min(a['loaded_projected_db'][s]),
                      maximum_abs_projection_phase_deg=max(abs(np.array(a['phase_deg'][s]))),
                      weak_basis_fit_rms=a['fit_best']))
        out.append(dict(B=B,useful_MACs_per_stage=B*N**2,profile=profile,seed=seed,db=db,trim_margin_db=margin,
                   model='depleted SFG and DFG, finite registered packet, saturated noisy native amplifier',
                   signed_or_IQ_two_stage_rms=float(np.linalg.norm(z[s]-target[s])/np.linalg.norm(target[s])),
                   each_stage=rr))
    return out
