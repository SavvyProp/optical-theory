"""Two flat, finite-pump DFG guides. One encodes a dot, the other writes its native carrier.

All traveling fields use square roots of photon number times the energy in pJ
of one 860 nm photon. Fourier-series squared norms are integrated over a 40 ps
period, so the native and idler energies carry their photon-frequency ratios.
"""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from math import ceil, log2, sqrt
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from scipy import fft

from area import HERE, row_layout, selector_stride


E0 = 6.62607015e-34 * 299792458 / 860e-9 * 1e12
DATA_RATIO = 860 / 1540
AMP_EFF = .121
SOURCE_EFF = .25
MAX_GAIN = 1000.
SATURATION_PJ = 30.


@dataclass(frozen=True)
class Setting:
    width: int = 64
    group: int = 1
    groups: int = 3
    brightness: float = 120000.
    slope: float = 4.
    write_angle: float = .27
    tag_angle: float = .40
    input_tap: float = .35
    margin_db: float = .15
    loop_db: float = .35
    pump_return_db: float = .30
    selector_db_per_level: float = .06
    selector_phase_rms: float = .002
    samples_per_tooth: int = 4
    packed_rows: int = 1
    stride_factor: int = 1
    return_filter: str = "native"
    steps: int = 6
    matrix_seed: int = 71031
    waveform_seed: int = 94741
    matter_seed: int = 41537
    compensation: bool = True
    complex_probes: bool = True
    calibrate_stage: bool = False
    calibration_samples: int = 2
    calibration_percentile: float = 50.
    resident_matrix_train: bool = False
    shared_pump_path: bool = True
    pump_extra_loss_db_m: float = 0.
    data_extra_loss_db_m: float = 0.
    amplifier_parallelism: int = 1
    passive_accumulator: bool = False
    input_refill_block: int = 1
    output_guard_center: float = 1.
    native_margin_fraction: float = .25
    input_class: str = "uniform"
    matrix_class: str = "real_dense"


def tt(c):
    return fft.ifft(c, axis=-1)*c.shape[-1]


def ff(x):
    return fft.fft(x, axis=-1)/x.shape[-1]


def power(x):
    return np.sum(np.abs(x)**2, axis=-1)


def dfg(state, coupling, steps):
    """Pump high in frequency. dq=p conj(b), db=p conj(q), dp=−qb.

    The RK4 updates retain the complete shaped pump, signal and idler fields.
    Each time sample conserves |q|²+|p|² and |b|²+|p|² in exact evolution.
    """
    q, b, p = state
    steps = max(steps, ceil(4 * coupling * np.max(np.abs(p)+np.abs(q)+np.abs(b))))
    h = coupling/steps
    for _ in range(steps):
        aq,ab,ap = p*b.conj(), p*q.conj(), -q*b
        Q,B,P = q+.5*h*aq, b+.5*h*ab, p+.5*h*ap
        bq,bb,bp = P*B.conj(),P*Q.conj(),-Q*B
        Q,B,P = q+.5*h*bq, b+.5*h*bb, p+.5*h*bp
        cq,cb,cp = P*B.conj(),P*Q.conj(),-Q*B
        Q,B,P = q+h*cq,b+h*cb,p+h*cp
        dq,db,dp = P*B.conj(),P*Q.conj(),-Q*B
        q = q + (h/6)*(aq+2*bq+2*cq+dq)
        b = b + (h/6)*(ab+2*bb+2*cb+db)
        p = p + (h/6)*(ap+2*bp+2*cp+dp)
    return q,b,p


def inverse_band(target, allowed, coupling, compensate):
    u=target.copy()
    if compensate:
        # The band-limited p(t) has more spectral harmonics in sinh(|p|)p/|p|.
        # Only its first N Fourier coefficients couple to populated input teeth
        # on the selected difference tooth. Prewarp those N coefficients.
        for _ in range(24):
            z=tt(u); a=np.abs(z); ph=np.exp(1j*np.angle(z))
            y=np.sinh(a)*ph
            res=target-ff(y); res[...,~allowed]=0
            if np.max(np.abs(res))<1e-8:
                break
            v=tt(res)*ph.conj()
            update=ph*(v.real/np.cosh(a)+1j*v.imag/(np.sinh(np.maximum(a,1e-12))/np.maximum(a,1e-12)))
            delta=ff(update);delta[...,~allowed]=0
            # The spectral support projection can make a full projected Newton
            # step too large. Backtrack against the actual coefficient error.
            old=float(np.linalg.norm(res))
            for multiplier in (1.,.5,.25,.125,.0625,.03125,.015625):
                trial=u+multiplier*delta
                v=tt(trial);a=np.abs(v)
                if a.max()>25:continue
                candidate=target-ff(np.sinh(a)*np.exp(1j*np.angle(v)))
                if np.linalg.norm(candidate[...,allowed])<old:
                    u=trial
                    break
            else:
                break
    return u/coupling


def compile_rows(w, s):
    n,m=s.width,s.packed_rows
    stride=selector_stride(n,s.stride_factor)
    nt=s.samples_per_tooth*stride*m
    # The single periodically rejecting selector accepts m dot frequencies on
    # precisely m*N programmable pump coefficients. Weights for row a occupy
    # the contiguous band a*N+j. A comb of m address tags follows in time.
    target=np.zeros((n//m,nt),complex)
    selected=np.concatenate([a*stride+np.arange(n) for a in range(m)])
    target[:,selected]=w.conj().reshape(n//m,m*n)*s.write_angle
    return inverse_band(target,np.isin(np.arange(nt),selected),sqrt(.008*s.slope),s.compensation)


def native_amp(field, target_gain, nominal_input_pj, rng, noise, *, two_periods=False, parallelism=1):
    """Saturating phase-insensitive amplifier or passive trim. Each packet adds its actual optical energy."""
    if target_gain < 1:
        return (np.sqrt(target_gain)*field + np.sqrt(1-target_gain)*vac(field.shape,rng,noise)),0.
    # Identical phase-registered parallel gain dies. The two coupler trees
    # each incur 0.03 dB per level. All rails draw electrical gain power.
    port=10**(-.03*log2(parallelism)/10)
    sat=parallelism*SATURATION_PJ
    if parallelism>1:
        field=attenuate(field,port,rng,noise)
        nominal_input_pj*=port
        target_gain/=port**2
    programmed = target_gain / max(.01,1-(target_gain-1)*nominal_input_pj/sat)
    programmed = min(programmed,MAX_GAIN)
    pin = power(field)*DATA_RATIO
    if two_periods:
        # One amplifier sees a continuous 80 ps optical packet.
        pin=pin.sum(axis=-1,keepdims=True)
    actual=1+(programmed-1)/(1+programmed*pin/sat)
    added = (actual-1)*pin
    out=np.sqrt(actual)[...,None]*field
    if noise:
        out+=np.sqrt(actual-1)[...,None]*vac(field.shape,rng,noise).conj()
    if parallelism>1:out=attenuate(out,port,rng,noise)
    return out,float(np.mean(added)/AMP_EFF)


def vac(shape,rng,noise):
    if not noise:
        return 0.
    return sqrt(E0/4)*(rng.normal(size=shape)+1j*rng.normal(size=shape))


def attenuate(x, transmission, rng, noise):
    return sqrt(transmission)*x+sqrt(1-transmission)*vac(x.shape,rng,noise)


def select_difference(idler,s,rng,noise,phase):
    """Actual two-period time window, causal delayed-MZI taps and discarded-port vacuum."""
    nt=idler.shape[-1]
    y=idler.reshape(-1,2*nt)
    trans=10**(-s.selector_db_per_level/10)
    for d in range(1,len(phase)+1):
        shift=nt//(2**d)
        rot=np.exp(1j*phase[d-1])
        delayed=rot*np.roll(y,shift,axis=-1)
        y=(y+delayed)/2
        if noise:
            # Vacuum in the unused spatial input is white on this finite grid.
            empty=vac(y.shape,rng,True)*sqrt(nt)
            y+=(empty-rot*np.roll(empty,shift,axis=-1))/2
            y=sqrt(trans)*y+sqrt(1-trans)*vac(y.shape,rng,True)*sqrt(nt)
        else:
            y*=sqrt(trans)
    return y[:,nt:]


@lru_cache(maxsize=32)
def native_response(nt,n,stride,packing,guard_center,margin_fraction):
    # Frequency in native 25 GHz increments. Eight packet periods resolve the
    # continuum, including sinc tails between comb teeth. Optimistic flat phase.
    freq=fft.fftfreq(8*nt,1/nt)
    gap=(n if packing==1 else max(1,stride-n+1))
    a=-(1+gap)*margin_fraction; b=n-1+(1+gap)*margin_fraction
    def transition(x):
        return .5+.5*np.sin(np.pi*np.clip(x,-.5,.5))
    h=transition(freq-a)*transition(b-freq)
    # Passive three-path splitter and reciprocal combiner. Relative delays
    # 0,T,2T produce a central field b and side copies (1-b)/2. Remove the
    # known common T delay from the envelope coordinate. Both rejected-port
    # noise and vacuum in the intervals bordering the packet are retained.
    h=h*(guard_center+(1-guard_center)*np.cos(2*np.pi*freq))
    return h,np.sqrt(np.maximum(0.,1-h*h))


def finite_native(field,n,stride,m,rng,noise,guard_center=1.,margin_fraction=.25):
    # Nonunitary filtering injects the rejected port's vacuum. Independent
    # vacuum also occupies the space outside the finite 40 ps input packet.
    nt=field.shape[-1]
    h,rejected=native_response(nt,n,stride,m,guard_center,margin_fraction)
    shape=(*field.shape[:-1],len(h));sl=slice(3*nt,4*nt)
    wide=np.zeros(shape,complex)+vac(shape,rng,noise)*sqrt(nt)
    wide[...,sl]=tt(field)
    out=fft.fft(wide,axis=-1)*h
    if noise:out+=fft.fft(vac(shape,rng,True)*sqrt(nt),axis=-1)*rejected
    return ff(fft.ifft(out,axis=-1)[...,sl])


def stage(w,x,s,rng,noise):
    n,k,m=s.width,s.group,s.packed_rows
    stride=selector_stride(n,s.stride_factor)
    nt=s.samples_per_tooth*stride*m
    slots=n//m
    if n % m:
        raise ValueError("Use an integer number of equally packed row groups")
    if nt%(1<<ceil(log2(n))) or len(x)%k:
        raise ValueError("Choose an integral temporal grid for all selector taps and full pulse cohorts")
    groups=len(x)//k
    g=sqrt(.008*s.slope)
    tap=s.input_tap
    metres_per_slot=.299792458/2.2*.320
    k_signal=1 if s.resident_matrix_train else k
    k_weight=slots if s.resident_matrix_train else 1
    actual_data_db=s.loop_db+s.data_extra_loss_db_m*(k_signal-1)*metres_per_slot
    actual_program_db=s.pump_return_db+s.pump_extra_loss_db_m*(k_weight-1)*metres_per_slot
    if s.resident_matrix_train and s.shared_pump_path:
        actual_program_db+=.06  # selected input and output path, nominal 0.03 dB per selector
    v=10**(-actual_data_db/10)
    rt=10**(-actual_program_db/10)
    wprog=compile_rows(w,s)
    target_tag=np.zeros(nt,complex);tag_bins=np.arange(m)*(stride+1)
    target_tag[tag_bins]=np.sinh(s.tag_angle)
    base_tag=inverse_band(target_tag,np.isin(np.arange(nt),tag_bins),g,True)
    ix=np.arange(n)
    phases=np.random.default_rng(s.matter_seed).normal(0,s.selector_phase_rms,ceil(log2(stride)))
    h0=np.prod((1+np.exp(1j*phases))/2)*10**(-len(phases)*s.selector_db_per_level/20)
    r=sqrt(tap/2)*s.write_angle*np.sinh(s.tag_angle)*abs(h0)
    common_amplitude=float(np.mean(np.cosh(g*np.abs(tt(base_tag)))))
    gb=1/(v*common_amplitude**2)
    if s.passive_accumulator and gb>1:raise ValueError("The native accumulator needs active gain at this read/return setting")
    gf=10**(s.margin_db/10)/r**2
    if s.return_filter=="release_only":gf/=s.output_guard_center**2
    energy={key:0. for key in ("shaped_program","row_tag","x_queue_gain","accumulator_gain","output_gain")}
    input_power=n*s.brightness*E0*DATA_RATIO
    x0=np.zeros((groups,k,nt),complex); x0[...,:x.shape[1]]=x.reshape(groups,k,-1)*sqrt(s.brightness*E0)
    if noise and x.shape[1]==n:
        x0[...,n:]=vac(x0[...,n:].shape,rng,True)
    dark=vac(x0.shape,rng,noise)
    xstore=np.stack(((x0+dark)/sqrt(2),(x0-dark)/sqrt(2)),axis=-2)
    acc=np.zeros_like(x0)+vac(x0.shape,rng,noise)
    if s.input_refill_block < 1:raise ValueError("Refill period must be positive")
    charges=np.ones(slots);block_start=np.zeros(slots,bool)
    if s.input_refill_block>1:
        # Only the start of each block amplifies a complete optical copy.
        # Subsequent taps have varying fractions so every row still receives
        # the same field. Reserve unit power for refilling the next block;
        # the final block consumes its copy completely.
        for start in range(0,slots,s.input_refill_block):
            stop=min(slots,start+s.input_refill_block);block_start[start]=True
            remaining=0 if stop==slots else 1
            for pos in reversed(range(start,stop)):
                remaining=tap+remaining/v;charges[pos]=remaining
    max_p_depletion=[0.,0.]
    final_outside=[]; return_outside=0.
    for i in range(slots):
        row=wprog[i]
        tag=np.roll(base_tag,i*m)*h0/abs(h0)
        pp=qq=None
        energy["shaped_program"]+=2*power(row)*(1+(k-1)*(1-rt))/(SOURCE_EFF*k)
        energy["row_tag"]+=power(tag)*(1+(k-1)*(1-rt))/(SOURCE_EFF*k)
        for u in range(k):
            if u==0:
                p=np.broadcast_to(row,(groups,2,nt))+vac((groups,2,nt),rng,noise)
                tagp=np.broadcast_to(tag,(groups,nt))+vac((groups,nt),rng,noise)
            else:
                # Matched passive coherent refill: returned field coefficient is rt.
                p=rt*pp+(1-rt)*row+sqrt(1-rt**2)*vac(pp.shape,rng,noise)
                tagp=rt*qq+(1-rt)*tag+sqrt(1-rt**2)*vac(qq.shape,rng,noise)
            inp=xstore[:,u]
            if block_start[i]:
                inp,charge=native_amp(inp,charges[i],input_power,rng,noise,
                                      two_periods=True,parallelism=s.amplifier_parallelism)
                energy["x_queue_gain"]+=charge/k
            take=min(1.,tap/charges[i])
            d=vac(inp.shape,rng,noise)
            work=sqrt(take)*inp+sqrt(1-take)*d
            keep=sqrt(1-take)*inp-sqrt(take)*d
            if i+1<slots:
                keep=attenuate(keep,v,rng,noise)
                charge=0.
                if s.input_refill_block==1:
                    keep,charge=native_amp(keep,1/((1-tap)*v),input_power*(1-tap)*v,rng,noise,two_periods=True,parallelism=s.amplifier_parallelism)
                if s.return_filter not in ("continuous","bypass","release_only"):
                    keep[...,n:]=vac(keep[...,n:].shape,rng,noise)
                # Continuous model carries all input-amplifier modes forward.
                xstore[:,u]=keep;energy["x_queue_gain"]+=charge/k
            idler=np.zeros_like(p)+vac(p.shape,rng,noise)
            _,b,pout=dfg((tt(work),tt(idler),tt(p)),g,s.steps)
            b=select_difference(b,s,rng,noise,phases)
            pump_stop=(m-1)*stride+n
            pp=ff(pout);pp[...,pump_stop:]=vac(pp[...,pump_stop:].shape,rng,noise)
            read=acc[:,u]
            q,_,pout=dfg((tt(read),b,tt(tagp)),g,s.steps)
            y=ff(q)
            qq=ff(pout);qq[...,pump_stop:]=vac(qq[...,pump_stop:].shape,rng,noise)
            if not noise:
                max_p_depletion[0]=max(max_p_depletion[0],float(np.max(1-power(pp)/power(p))))
                max_p_depletion[1]=max(max_p_depletion[1],float(np.max(1-power(qq)/power(tagp))))
            if not noise:
                outside=power(y[...,n:])/np.maximum(1e-15,power(y))
                return_outside=max(return_outside,float(np.max(outside)))
                if i+1==slots: final_outside.extend(outside.tolist())
            if s.return_filter=="continuous":
                y=finite_native(y,n,stride,m,rng,noise)
            elif s.return_filter in ("bypass","release_only"):
                pass
            elif s.return_filter=="native" or i+1==slots:
                # Conservative treatment of the final interface requires a
                # reported raw rejection burden even when the model projects it.
                y[...,n:]=vac(y[...,n:].shape,rng,noise)
            elif s.return_filter!="none":
                raise ValueError("Use 'native' or 'none' for the accumulator passband")
            if i+1<slots:
                y=attenuate(y,v,rng,noise)
                y,charge=native_amp(y,gb,(i+1)*m*s.brightness*E0*DATA_RATIO*r*r*v,rng,noise,parallelism=s.amplifier_parallelism)
                energy["accumulator_gain"]+=charge/k
            else:
                y,charge=native_amp(y,gf,input_power*r*r,rng,noise,parallelism=s.amplifier_parallelism)
                energy["output_gain"]+=charge/k
                if s.return_filter=="release_only":
                    y=finite_native(y,n,stride,m,rng,noise,s.output_guard_center,s.native_margin_fraction)
            acc[:,u]=y
    out_width=nt if s.return_filter in ("continuous","bypass","release_only") else n
    out=acc[...,:out_width].reshape(-1,out_width)/sqrt(s.brightness*E0)
    return out,dict(rails_fj_mac={z:float(yval*1000/n**2) for z,yval in energy.items()},
                    energy_fj_mac=sum(energy.values())*1000/n**2,
                    desired_output_power_gain_db=10*np.log10(gf),mean_field_formula=r,
                    max_shaped_and_tag_depletion=max_p_depletion,
                    max_raw_outside_native_power_per_visit=return_outside if not noise else None,
                    max_raw_outside_native_power_at_handoff=max(final_outside,default=None),
                    data_return_db=actual_data_db,pump_return_db=actual_program_db,uncompensated_or_programmed=s.compensation)


def normalized(w):
    return w/np.linalg.norm(w,axis=1,keepdims=True)


def run(s,noise=False):
    rg=np.random.default_rng(s.matrix_seed)
    ws=[normalized(rg.normal(size=(s.width,s.width))) for _ in range(2)]
    if s.matrix_class=='complex_dense':
        ws=[normalized(w+1j*normalized(rg.normal(size=w.shape))) for w in ws]
    elif s.matrix_class=='rank_one':
        ws=[normalized(np.outer(rg.choice([-1.,1.],s.width),rg.normal(size=s.width))) for _ in ws]
    elif s.matrix_class=='identity':
        ws=[np.eye(s.width) for _ in ws]
    elif s.matrix_class!='real_dense':raise ValueError(s.matrix_class)
    rg=np.random.default_rng(s.waveform_seed)
    x=rg.uniform(-sqrt(3),sqrt(3),(s.group*s.groups,s.width))
    if s.complex_probes:
        x=(x+1j*rg.uniform(-sqrt(3),sqrt(3),x.shape))/sqrt(2)
    if s.input_class in ('equal_power_one_hot','unit_one_hot'):
        rows=len(x); x=np.zeros_like(x)
        indices=rg.integers(s.width,size=rows)
        x[np.arange(rows),indices]=rg.choice([-1.,1.],rows)*(sqrt(s.width) if s.input_class=='equal_power_one_hot' else 1.)
    elif s.input_class!='uniform':raise ValueError(s.input_class)
    rng=np.random.default_rng(s.waveform_seed+6881)
    y=x+vac(x.shape,rng,noise)/sqrt(s.brightness*E0)
    target=x; rows=[];gains=[]; trims=[]
    for w in ws:
        previous=y
        operating=s
        if s.calibrate_stage:
            # W-specific native gain is learned from an independent calibration
            # stream. Never use the held-out vectors (or their gain) as feedback.
            cg=np.random.default_rng(s.matrix_seed+18411+len(rows))
            ntrain=s.group*ceil(s.calibration_samples/s.group)
            train=(cg.normal(size=(ntrain,s.width))
                   + 1j*cg.normal(size=(ntrain,s.width)))/sqrt(2)
            pred,_=stage(w,train,replace(s,margin_db=0.),cg,False)
            ref=train@w.T
            gain=float(np.percentile(20*np.log10(abs(np.sum(pred[:,:s.width]*ref.conj(),axis=1)/power(ref))),s.calibration_percentile))
            operating=replace(s,margin_db=s.margin_db-gain)
        trims.append(operating.margin_db)
        y,ledger=stage(w,y,operating,rng,noise)
        ref=previous[:,:s.width]@w.T
        target=target@w.T
        if not noise:
            calc=20*np.log10(np.abs(np.sum(y[:,:s.width]*ref.conj(),axis=1)/power(ref)))
            gains.append(float(np.min(calc)))
        rows.append(ledger)
    return dict(config=asdict(s),finite_vacuum=noise,stages=rows,
                measured_two_stage_relative_error=float(np.linalg.norm(y[:,:s.width]-target)/np.linalg.norm(target)),
                two_stage_complete_temporal_relative_error=float(np.sqrt(np.linalg.norm(y[:,:s.width]-target)**2+np.linalg.norm(y[:,s.width:])**2)/np.linalg.norm(target)),
                minimum_stage_projected_gain_db=gains, calibrated_margin_commands_db=trims,
                energy_fj_mac_per_stage=[a["energy_fj_mac"] for a in rows],
                max_native_input_or_output_teeth=s.width,
                optical_mask_addresses_including_address_tags=s.width*s.packed_rows,
                shape_and_tag_span_THz=((s.packed_rows-1)*selector_stride(s.width,s.stride_factor)+s.width-1)*.025,
                guided_visits_per_guide=s.width//s.packed_rows,
                native_output_comb="Same 25 GHz fields and 40 ps packet, with fixed latency",
                nominal_area_mm2=row_layout(s.width,s.group,packed_rows=s.packed_rows,stride_factor=s.stride_factor,resident_matrix_train=s.resident_matrix_train,
                                            shared_pump_path=s.shared_pump_path,amplifier_parallelism=s.amplifier_parallelism,
                                            output_guard_center=s.output_guard_center,passive_accumulator=s.passive_accumulator)["area_mm2"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="{}")
    parser.add_argument("--noise",action="store_true")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    setting=Setting(**json.loads(args.config));start=time.monotonic()
    result=run(setting,args.noise);result["simulation_wall_s"]=time.monotonic()-start
    if args.out:
        args.out.write_text(json.dumps(result,indent=2)+"\n")
    else:
        print(json.dumps(result,indent=2))
