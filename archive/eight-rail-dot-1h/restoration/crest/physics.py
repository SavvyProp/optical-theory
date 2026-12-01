"""Finite native-word precompilation for a lossy causal ring all-pass decoder."""
from dataclasses import asdict,dataclass
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from amplifier import PORT,F,D,N,RAILS,NativePSA,native_spectra,logical_coordinates
from cascade import Candidate,pump_settings,weight,MIX

T=1000./24

@dataclass(frozen=True)
class RingBank:
    delays_bins:tuple=()
    rho:float=.618
    group_index:float=2.2
    guide_loss_db_cm:float=.76
    insertion_per_ring_db:float=.12
    inverse:str='fit'
    rail_mix:bool=False
    spatial_transform_db:float=.30
    rail_delay_bins:tuple=()
    native_only:bool=True
    input_decoder:bool=False

def hardware(bank,f,advance=0.):
    offset=np.asarray(f)-(F-1)/2
    w=2*np.pi*offset/T
    h=np.ones_like(w,dtype=complex)
    for ticks in bank.delays_bins:
        tau=ticks*T/F
        length=tau*.299792458/bank.group_index
        q=10**(-bank.guide_loss_db_cm*length/10/20)
        d=q*np.exp(-1j*w*tau)
        # Single bus, passive all-pass with round-trip field attenuation.
        h*=10**(-bank.insertion_per_ring_db/20)*(bank.rho-d)/(1-bank.rho*d)
    return h*np.exp(1j*w*advance)

@lru_cache(maxsize=32)
def compiler(bank,fs,pad):
    base=Candidate(terminal_pad=pad,oversample=fs//F)
    probe=NativePSA(pump_settings(base),9371,photo_noise=False)
    ns=3*fs
    frequencies=probe.cell.f
    term=probe.cell.out_filter
    # Complete real Hermitian temporal basis. The native port uses its 128
    # inner logical coordinates; four guard modes are available to a physical
    # 132-row dot compiler on each output rail.
    f=np.arange(F)-(F-1)/2
    basis=np.exp(-2j*np.pi*np.outer(f,(np.arange(F)+.5)/F))/np.sqrt(F)
    def embed(columns):
        a=np.zeros((ns,columns.shape[-1]),complex)
        a[fs:2*fs]=np.fft.ifft(columns,n=fs,axis=0)*fs
        return a
    target=embed(PORT)
    carrier_terms=term[3*np.arange(F)]
    pre0=PORT/carrier_terms[:,None]
    if bank.rail_delay_bins:
        steps=np.array(bank.rail_delay_bins)
        if len(steps) not in (1,2,3):raise ValueError("1,2,or 3 Walsh dimensions")
        delays=np.array([sum(steps[j]*((rail>>j)&1) for j in range(len(steps))) for rail in range(RAILS)])*T/F
        lengths=delays*.299792458/bank.group_index
        from scipy.linalg import hadamard
        nr=2**len(steps);mix=np.kron(np.eye(RAILS//nr),hadamard(nr)/np.sqrt(nr))
        advance=(min(delays)+max(delays))/2
        # Two static H transforms with 0.1 dB excess per 2x2 site crossed.
        transmission=10**(-(2*bank.spatial_transform_db*len(steps)/3+bank.guide_loss_db_cm*lengths/10)/20)
        h=transmission[:,None]*np.exp(-2j*np.pi*(frequencies[None,:]-(F-1)/2)/T*(delays[:,None]-advance))
        usable=pre0 if bank.native_only else basis
        fft=np.fft.fft(embed(usable),axis=0)
        program=[];errs=[]
        for spectral in h:
            if bank.inverse=='per-carrier':
                mat=PORT/(carrier_terms*spectral[3*np.arange(F)])[:,None]
            else:
                z=np.fft.ifft(fft*(spectral*term)[:,None],axis=0)
                mat=usable@np.linalg.solve((z.conj().T@z).real+.001*fs*np.eye(usable.shape[1]),(z.conj().T@target).real)
            delivered=np.fft.ifft(np.fft.fft(embed(mat),axis=0)*(spectral*term)[:,None],axis=0)
            program.append(mat);errs.append(np.linalg.norm(delivered-target)/np.linalg.norm(target))
        P=np.stack(program)
        return P,(mix,h),dict(advance_ps=float(advance),constructor_rms=float(np.sqrt(np.mean(np.array(errs)**2))),
             matrix_weight_factor=float(np.linalg.norm(P)**2/8/np.linalg.norm(pre0)**2),
             ring_lengths_mm=[],differential_lengths_mm=lengths.tolist(),delay_range_ps=[float(min(delays)),float(max(delays))],
             coupler_sites=8*len(steps),path_excess_db=2*bank.spatial_transform_db*len(steps)/3,
             hermitian_error=float(abs(P-P[:,::-1].conj()).max()))
    if not bank.delays_bins:
        delivered=np.fft.ifft(np.fft.fft(embed(pre0),axis=0)*term[:,None],axis=0)
        residual=float(np.linalg.norm(delivered-target)/np.linalg.norm(target))
        return pre0,np.ones(ns,complex),dict(advance_ps=0.,matrix_weight_factor=1.,constructor_rms=residual,
            worst_static_rail_crest=float(abs(embed(pre0)).max()),ring_lengths_mm=[],delay_range_ps=[0.,0.])
    omega=(frequencies-(F-1)/2)*2*np.pi/T
    fft=np.fft.fft( embed(basis),axis=0)
    # Quadratic Gram is invariant to a common clock shift. A small regularizer
    # guards the finite-aperture least-squares inverse against ringing.
    d0=hardware(bank,frequencies)
    x=np.fft.ifft(fft*(d0*term)[:,None],axis=0)
    gram=(x.conj().T@x).real+.001*fs*np.eye(F)
    inverse=np.linalg.inv(gram)
    duration=sum(bank.delays_bins)*T/F
    best=None
    for advance in np.linspace(0.,1.6*duration,9):
        h=hardware(bank,frequencies,advance)
        if bank.inverse=='per-carrier':
            P=PORT/(carrier_terms*hardware(bank,np.arange(F),advance))[:,None]
        else:
            z=np.fft.ifft(fft*(h*term)[:,None],axis=0)
            P=basis@(inverse@((z.conj().T@target).real))
        delivered=np.fft.ifft(np.fft.fft(embed(P),axis=0)*(h*term)[:,None],axis=0)
        rms=np.linalg.norm(delivered-target)/np.linalg.norm(target)
        penalty=rms+.002*np.mean(abs(P)**2)/np.mean(abs(pre0)**2)
        if best is None or penalty<best[0]:best=penalty,P,h,float(advance),float(rms)
    _,P,h,advance,rms=best
    ts=np.linspace(0,F-1,8193)
    phase=np.unwrap(np.angle(hardware(bank,ts)))
    gd=-np.gradient(phase,ts*2*np.pi/T)
    lengths=np.array(bank.delays_bins)*T/F*.299792458/bank.group_index
    return P,h,dict(advance_ps=advance,constructor_rms=rms,
        matrix_weight_factor=float(np.linalg.norm(P)**2/np.linalg.norm(pre0)**2),
        worst_static_rail_crest=float(abs(embed(P)).max()),delay_range_ps=[float(gd.min()),float(gd.max())],
        ring_lengths_mm=lengths.tolist(),hermitian_error=float(abs(P-P[::-1].conj()).max()))

def config():
    # Mirror the finite full-system candidate frozen in qualification/tune-01.
    return Candidate(loss_db=40.,input_gain_db=8.,input_length_mm=.82,output_length_mm=4.8,
        input_coupler=.54,output_coupler=.63,input_extra_db=0.,output_nominal_extra_db=.35,
        mask_boost_db=.62,input_feed_scale=1.13,output_feed_loading=1.3,
        input_cold_scale=1.02,guard_ps=2.,terminal_pad=12.,return_db=1.7,
        matrix_noise_factor=1.08,preemphasis=True)

@lru_cache(maxsize=24)
def front_transform(bank,M,pad):
    c=config()
    probe=NativePSA(pump_settings(c,input_side=True),1791,photo_noise=False)
    _,(arm,h),meta=compiler(bank,M,pad)
    lengths=np.asarray(meta['differential_lengths_mm'])
    tr=10**(-(meta['path_excess_db']+bank.guide_loss_db_cm*(max(lengths)-lengths)/10)/20)
    # Complementary positive path lengths give the conjugate phase up to one
    # common real clock delay. The two losses on a path are charged separately.
    hr=tr[:,None]*np.exp(-1j*np.angle(h))
    ns=M*3;basis=np.zeros((ns,D),complex)
    basis[M:2*M]=np.fft.ifft(PORT,n=M,axis=0)*M
    transforms=[]
    for hi in hr:
        ew=np.fft.ifft(np.fft.fft(basis,axis=0)*hi[:,None],axis=0)
        s=np.fft.fft(ew[M:2*M],axis=0)[:F]/M
        A=(PORT.conj().T@s).real
        # A bounded ridge inverse prevents a nearly erased edge degree of
        # freedom from forcing an arbitrarily expensive programmed weight.
        transforms.append(np.linalg.solve(A.T@A+.025*np.eye(D),A.T+.025*np.eye(D)))
    return arm,hr,np.array(transforms)

def run(bank,seed,calls,kind,fraction,coordinate=64):
    c=config();M=F*c.oversample
    P,decoder,cal=compiler(bank,M,c.terminal_pad)
    mix=MIX if bank.rail_mix else np.eye(RAILS)
    tm=10**(-bank.spatial_transform_db/20) if bank.rail_mix else 1.
    if bank.input_decoder:
        arm_in,hi,cin=front_transform(bank,M,c.terminal_pad)
    def shape(logical):
        z=mix@logical.reshape(RAILS,D)/tm
        if bank.rail_delay_bins:
            arm,h=decoder
            return arm.T @ np.einsum('mfd,md->mf',P,arm@z)
        return z@P.T
    r=np.random.default_rng(seed)
    xs=r.uniform(-np.sqrt(3),np.sqrt(3),(calls,N))
    if kind=='dense':
        weights=[weight(seed,k,None) for k in range(2)]
    else:
        norm=np.sqrt(N);x0=np.sign(xs[0]);end=np.sign(xs[-1])
        weights=[]
        dense=np.sign(r.normal(size=N))
        q=np.zeros(N)
        if kind=='focus-rail':
            q[:D]=np.sign(r.normal(size=D))/np.sqrt(D)
        elif kind=='hidden':
            # Analytical fixed-energy real output maximizing one pre-PSA
            # sample after its weight precompilation and spatial rotation.
            if bank.rail_delay_bins:
                arm,h=decoder
                # One 1024-real-unit external vector chosen for the largest
                # temporal sample on one actual amplifier rail.
                basis=np.einsum('ml,ltd,ls->mtsd',arm.T,np.fft.ifft(P,n=M,axis=1)*M,arm@mix)
                temporal=(basis[0].reshape(M,N)*np.exp(-2j*np.pi*(F-1)/2*np.arange(M)[:,None]/M)).real
                q=temporal[np.argmax(np.linalg.norm(temporal,axis=1))].copy()
            else:
                t=np.fft.ifft(P,n=M,axis=0)*M
                mid=(F-1)/2
                temporal=(t*np.exp(-2j*np.pi*mid*np.arange(M)[:,None]/M)).real
                k=np.argmax(np.linalg.norm(temporal,axis=1))
                q=(mix.T[:,0,None]*temporal[None,k,:]).ravel()
            q/=np.linalg.norm(q)
        elif kind=='focus':
            q[coordinate]=1.
        else:raise ValueError(kind)
        dense-=q*(q@dense);dense/=np.linalg.norm(dense)
        target=norm*(np.sqrt(fraction)*q+np.sqrt(1-fraction)*dense)
        for a,b in [(x0,target),(target,end)]:
            diff=a-b;weights.append(np.eye(N)-2*np.outer(diff,diff)/(diff@diff))
        xs=np.broadcast_to(x0,(calls,N)).copy()
    field=None;logical=xs;stages=[]
    for st,w in enumerate(weights):
        out=NativePSA(pump_settings(c),seed+2831*st)
        inp=NativePSA(pump_settings(c,input_side=True),seed+2831*st+42423)
        target=logical@w.T
        incoming=[];errors=[];gains=[];crests=[];peak_desired=[];outlier=[];physical_peak=[]
        for j in range(calls):
            ideal=out.spectrum_to_wave(native_spectra(target[j]))
            if field is None:
                raw=inp.spectrum_to_wave(native_spectra(xs[j]));raw+=inp.vacuum(raw.shape)
            else:raw=field[j]
            loc=logical_coordinates(inp.wave_to_spectrum(raw)).conj()@w.T
            local=out.spectrum_to_wave(native_spectra(loc))
            delivered=raw
            if bank.input_decoder:
                z=inp.cell.advance(arm_in@raw,hi)
                z+=inp.cell.advance(inp.vacuum(raw.shape),np.sqrt(np.maximum(0.,1-abs(hi)**2)))
                delivered=arm_in.T@z
            active,_=inp.apply(delivered)
            zz=logical_coordinates(inp.wave_to_spectrum(active)).conj()
            if bank.input_decoder:
                q=arm_in@zz.reshape(RAILS,D)
                zz=(arm_in.T@np.einsum('mij,mj->mi',cin,q)).reshape(1,N)
            value=zz@w.T
            # Compile the matrix output into the mixer basis. Only one physical
            # Hadamard network is needed, after amplification.
            shaped=shape(value)
            early=out.spectrum_to_wave(shaped)
            ideal_shaped=out.spectrum_to_wave(shape(target[j]))
            wanted=ideal_shaped[...,M:2*M]
            power=abs(wanted)**2
            crests.append(float(np.max(power)/np.mean(power)))
            # Native input calibrated in photons per unit modal coordinate.
            peak_desired.append(float(power.max()*c.brightness*1.2899e-19/(T*1e-12)))
            rel=(power/power.mean()).ravel()
            outlier.append(float(np.sum(rel[rel>16])/rel.sum()))
            matrix=10**(-(c.loss_db+c.input_gain_db-c.mask_boost_db)/20)
            early*=matrix
            early+=out.vacuum(early.shape,c.matrix_noise_factor)
            measured,coherent=out.apply(early)
            arm,h=(decoder if bank.rail_delay_bins else (np.eye(RAILS),decoder))
            measured=arm.T@(out.cell.advance(arm@measured,h)+out.cell.advance(out.vacuum(measured.shape),np.sqrt(np.maximum(0,1-abs(h)**2))))
            coherent=arm.T@out.cell.advance(arm@coherent,h)
            if bank.rail_mix:
                measured=tm*(mix.T@measured)+out.vacuum(measured.shape,1-tm**2)
                coherent=tm*(mix.T@coherent)
            errors.append(float(np.linalg.norm(measured-ideal)**2/np.linalg.norm(ideal)**2))
            gains.append(float(20*np.log10(abs(np.vdot(local,coherent))/np.vdot(local,local).real)))
            power=abs(measured[...,M:2*M])**2
            physical_peak.append(float(power.max()*c.brightness*1.2899e-19/(T*1e-12)))
            incoming.append(measured)
        om,im=out.meter(),inp.meter()
        stages.append(dict(whole_field_rms=float(np.sqrt(np.mean(errors))),local_gain_min=min(gains),
            target_peak_to_average=float(np.mean(crests)),target_precompiled_peak_w=float(np.mean(peak_desired)),
            energy_fraction_over_16x_mean=float(np.mean(outlier)),observed_native_peak_w=float(np.mean(physical_peak)),
            input_amp_fj_mac=im['supplied_fj_mac'],output_amp_fj_mac=om['supplied_fj_mac'],
            pump_peak_w=max(om['actual_peak_w_per_guide'],im['actual_peak_w_per_guide'])))
        field=incoming;logical=target
    cost=(np.linalg.norm(cin)**2/N) if bank.input_decoder else 1.
    return dict(bank=asdict(bank),calibration=cal,kind=kind,seed=seed,calls=calls,fraction=fraction,coordinate=coordinate,
        stages=stages,extra_dfg_weight_ratio=float(cost*cal['matrix_weight_factor']/tm**2))
