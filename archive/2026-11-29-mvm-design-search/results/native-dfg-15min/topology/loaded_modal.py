"""Two spatial pump/data modes driving one native collected idler in each guide.

Build once with cc -O3 -fPIC -shared -std=c99 multimode.c -o /tmp/native_dfg_15min_multimode_v2.so
and run OPENBLAS_NUM_THREADS=1 <python> loaded_modal.py --seed X.
"""
import argparse
import ctypes
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from probe import N, OUT, PHOTON_PJ, fit_masks, matrix, relative

lib=ctypes.CDLL('/tmp/native_dfg_15min_multimode_v2.so')
lib.integrate.argtypes=[ctypes.c_long,np.ctypeslib.ndpointer(np.complex128,flags='C_CONTIGUOUS'),ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int]
SLOPE=.032
BRIGHT=180000.
AMP_EFF=.121
DATA_SPLIT=4
IDLER_COMBINE=2
DEPTH=16
FIELD_RETURN=10**(-.3/20)
ROUTE_DB=.00545
GATE_DB=.03
COLD_INC=.25
SUB=6


def integrate(state,cross,brightness,steps=5,odd_ratio=1.):
    lib.integrate(state.shape[1]*state.shape[2],state,cross,SLOPE*2*PHOTON_PJ*brightness,np.sqrt(odd_ratio),steps)


def invariants():
    rng=np.random.default_rng(3719)
    state=np.ascontiguousarray((rng.normal(size=(6,1,32))+1j*rng.normal(size=(6,1,32)))*.15)
    def quantities(y):
        data=np.sum(abs(y[:2])**2,axis=0)
        idler=np.sum(abs(y[2:4])**2,axis=0)
        pump=np.sum(abs(y[4:])**2,axis=0)
        return [data-idler,pump+data*(SLOPE*2*PHOTON_PJ*BRIGHT)]
    old=quantities(state)
    integrate(state,.72,BRIGHT,steps=16)
    return float(np.max(abs(np.array(quantities(state))-old)))


def fit_parameters(w,gain_db):
    gain=10**(gain_db/10)
    # Output budget includes a 0.30 dB post-demux interface, one input & one
    # release 0.03 dB switch, and every loop's excess switch/route loss.
    exit_db=.30+2*GATE_DB
    hop_db=2*GATE_DB+ROUTE_DB
    g_eff=gain*10**(-(exit_db+hop_db*(DEPTH-1))/10)
    # Two full periods of signal cost 1/sqrt(2) field. Pump slots only need
    # 40+15*40/64 ps; no second full 40-ps pump pulse is priced.
    masks,_=fit_masks(w,DEPTH,weighted=True)
    p=masks*np.sqrt(2*DATA_SPLIT*IDLER_COMBINE/g_eff)
    guards=(DEPTH-1)*SUB
    pulse=np.fft.ifft(p,n=N*SUB,axis=-1)*N*SUB
    return np.concatenate((pulse,pulse[:,:guards]),axis=-1)


@lru_cache(maxsize=2)
def guard_gram_inverse(ns,guard):
    basis=np.exp(2j*np.pi*np.outer(np.arange(guard),np.arange(2*N-1))/ns)
    return np.linalg.inv(np.eye(2*N-1)+basis.conj().T@basis/ns)


def project_pump(y):
    # Orthogonal projection in the actual energy norm of the extended packet.
    # The duplicated prefix gives the controlled Fourier basis a non-identity
    # Gram matrix. This projection is passive even for depleted/distorted fields.
    ns=N*SUB
    guard=y.shape[-1]-ns
    rhs=y[...,:ns].copy()
    rhs[...,:guard]+=y[...,ns:]
    fourier=np.fft.fft(rhs)/ns
    coefficients=fourier[...,:2*N-1]@guard_gram_inverse(ns,guard).T
    proj=np.fft.ifft(coefficients,n=ns)*ns
    return np.concatenate((proj,proj[...,:guard]),axis=-1)


def field(pulses,x,gain_db,brightness=BRIGHT,*,cross=0.,mode_phase=0.,mode_slope_ratio=1.,
          store=None,mean=None,u=.72,learn=False,steps=5,drift=0.,output_leakage=0.):
    # x dimensions (independent streams, teeth), or all training/basis vectors
    # in parallel. Schedule all four data channels, two selected idler channels.
    ns=N*SUB
    ng=(DEPTH-1)*SUB
    stage=np.zeros((len(x),N),complex)
    cost=nom=depletion=outside=total=0.
    new={}
    hop_db=2*GATE_DB+ROUTE_DB
    first_phase=np.arange(N)
    for branch in range(2):
        lanes=np.array([branch*2,branch*2+1])
        starts=lanes*DEPTH
        phase=np.exp(2j*np.pi*starts[:,None]*first_phase/N)
        f=np.fft.ifft(x[None,:,:]*phase[:,None,:],n=ns,axis=-1)*ns
        guards=f[:,:,:ng]
        a=np.concatenate((f,guards),axis=-1)/np.sqrt(2*DATA_SPLIT)*10**(-GATE_DB/20)
        b=np.zeros((2,len(x),ns+ng),complex)
        for v in range(DEPTH):
            id=(branch,v)
            target=pulses[starts+v][:,None,:]
            # The guard integral is normalized to a single 40-ps period.
            cold=float(np.sum(abs(target)**2)/ns/SLOPE)
            nom+=cold
            if store is None or id not in store:
                inc=np.broadcast_to(target,(2,len(x),ns+ng))
                paid=cold
            else:
                expected=mean[id][:,None,:] if mean is not None else target
                drive=(target-u*FIELD_RETURN*expected)/np.sqrt(1-u*u)
                paid=float(np.sum(abs(drive)**2)/ns/SLOPE)
                inc=(u*FIELD_RETURN*np.exp(1j*drift)*store[id]+np.sqrt(1-u*u)*drive)
            cost+=paid
            # 'inc' is the actual photon-normalized pump under both equal
            # reference couplings. A power-eta change for the odd lane is
            # implemented symmetrically in the seeded and pump equations.
            actual=np.array(inc)
            actual[1]*=np.exp(1j*mode_phase)
            s=np.ascontiguousarray(np.concatenate((a,b,actual)))
            integrate(s,cross,brightness,steps=steps,odd_ratio=mode_slope_ratio)
            a,b,back=s[:2],s[2:4],s[4:]
            # The measured optical return is projected onto the same controlled
            # modes, including the finite temporal guard.
            if store is not None or learn:
                restored=project_pump(back)
                # undo only deterministic phase convention for resident basis
                restored[1]*=np.exp(-1j*mode_phase)
                new[id]=restored.mean(axis=1) if learn else restored
                depletion+=float(np.sum(abs(inc)**2-abs(restored)**2)/len(x)/ns/SLOPE)
            if v+1<DEPTH:
                a=np.pad(a[:,:,SUB:],((0,0),(0,0),(0,SUB)))*10**(-(.4+hop_db)/20)
                b=b*10**(-(.5+hop_db)/20)
        selected=b[0,:,:ns]+output_leakage*(a[0,:,:ns]+a[1,:,:ns])
        full=np.fft.fft(selected)/ns
        total+=float(np.sum(abs(full)**2))
        outside+=float(np.sum(abs(full[:,N:])**2))
        stage+=full[:,:N]*np.sqrt(10**(gain_db/10)/IDLER_COMBINE)*10**(-(.30+GATE_DB)/20)
    if store is not None:store.update(new)
    return stage,dict(incident=nom,paid=cost,loss=depletion,outside=outside/max(total,1.e-20)),new


def inverse(w,gain_db,iters=3):
    # The optical plant and reference target only; no test vectors used. An
    # effective fixed-pump field is anti-linear; columns of I suffice.
    program=w.astype(complex).copy()
    history=[]
    for j in range(iters+1):
        p=fit_parameters(program,gain_db)
        transfer=field(p,np.eye(N),gain_db,brightness=0.,steps=4)[0].T
        err=relative(transfer,w)
        history.append(err)
        if j<iters:program+=.9*(w-transfer)
    return p,history


def evaluate(seed,gain_db,calls,streams,scenarios,trim_db=0.):
    rng=np.random.default_rng(seed)
    w=[matrix(rng,N),matrix(rng,N)]
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),size=(calls,streams,N))
    cal=rng.uniform(-np.sqrt(3),np.sqrt(3),size=(24,N))
    prof=[]
    # Finite NF candidate estimate for the output SOA, assuming this device
    # holds programmed gain without saturation. Sampled fresh independent
    # noise through the depleted next stage. DFG quantum vacuum separate.
    gain=10**((gain_db+trim_db)/10)
    noise=rng.normal(size=(2,calls,streams,N,2))
    noise=(noise[...,0]+1j*noise[...,1])*np.sqrt(1.58*(gain-1)/(2*BRIGHT))
    progs=[inverse(a,gain_db,3) for a in w]
    programs=[p for p,_ in progs]
    for label,eps,phase,ratio,drift in scenarios:
        means=[field(p,cal,gain_db,learn=True,cross=eps)[2] for p in programs]
        memory=[{},{}]
        ys=[];zs=[];inputs=[];ys0=[];zs0=[]
        rails=[[],[]];ms=[[],[]];gu=[]
        cold=[]
        for i,vec in enumerate(x):
            y0=vec@w[0].T;z0=y0@w[1].T
            fields=vec
            for k in range(2):
                out,m,_=field(programs[k],fields,gain_db,cross=eps,mode_phase=phase,
                     mode_slope_ratio=ratio,store=memory[k],mean=means[k],drift=drift)
                # A fixed-gain linear output amplifier supplies both coherent
                # optical power and an NF=5 dB optical ASE allowance.
                out*=10**(trim_db/20)
                amp_pj=PHOTON_PJ*((1-1/gain)*BRIGHT*np.sum(abs(out)**2)/len(vec)+1.58*(gain-1)*N)/AMP_EFF
                rails[k].append([1000/N**2*m['paid']/COLD_INC,1000/N**2*amp_pj])
                ms[k].append([m['incident'],m['paid'],m['loss'],m['outside']])
                fields=out+noise[k,i]
                if k==0:ys.append(fields)
            zs.append(fields);ys0.append(y0);zs0.append(z0);inputs.append(vec)
        z=np.array(zs);y=np.array(ys);zf=np.array(zs0);yf=np.array(ys0)
        # Absolute complex coherent projection gain: modulus handles a single
        # output phase offset; signed gain tolerance also needs native RMS.
        gain1=20*np.log10(np.abs(np.sum(y*yf.conj(),axis=-1))/np.sum(abs(yf)**2,axis=-1))
        target2=np.array(ys).conj()@w[1].T
        gain2=20*np.log10(np.abs(np.sum(z*target2.conj(),axis=-1))/np.sum(abs(target2)**2,axis=-1))
        prof.append(dict(seed=seed,scenario=label,cross_field=eps,mode_phase_rad=phase,
            mode_slope_ratio=ratio,pump_loop_drift_rad=drift,visits_per_guide=DEPTH,
            calls=calls,streams=streams,calibration_columns=24,cold_switch_fill=True,
            gain_db=gain_db,trim_db=trim_db,compiler_histories=[h for _,h in progs],
            two_stage_native_rms=relative(z,zf),one_stage_native_rms=relative(y,yf),
            min_projected_db=[float(gain1.min()),float(gain2.min())],mean_projected_db=[float(gain1.mean()),float(gain2.mean())],
            avg_stage_core_fj_mac=np.mean(rails,axis=1).sum(axis=1).tolist(),
            first_stage_rails_fj_mac=dict(zip(('weight','amplifier'),np.mean(rails[0],axis=0))),
            cold_stage_core_fj_mac=np.array(rails)[:,0,:].sum(axis=1).tolist(),
            cold_stage_weight_fj_mac=np.array(rails)[:,0,0].tolist(),
            mean_incident_paid_returnloss_pj_and_outside_power=np.mean(ms,axis=1).tolist()))
    return prof


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=101)
    ap.add_argument('--gain',type=float,default=27.5)
    ap.add_argument('--trim',type=float,default=.65)
    ap.add_argument('--calls',type=int,default=24)
    ap.add_argument('--streams',type=int,default=2)
    ap.add_argument('--panel',default='default')
    args=ap.parse_args()
    modes=[('matched',0.,0.,1.,0.)]
    if args.panel=='stress':
        modes+=[('odd_parasite',.3,0.,1.,0.),('all_cross_terms',1.,0.,1.,0.),
                ('phase_5deg',0.,np.deg2rad(5.),1.,0.),
                ('odd_1db_low',0.,0.,10**(-.1),0.),
                ('resident_1deg',0.,0.,1.,np.deg2rad(1.))]
    rows=evaluate(args.seed,args.gain,args.calls,args.streams,modes,args.trim)
    p=OUT/f"loaded-{args.seed}-{args.gain}-{args.calls}-{args.panel}-t{args.trim}.json"
    p.write_text(json.dumps(dict(rk4_conservation_absolute=invariants(),records=rows),indent=2)+'\n')
