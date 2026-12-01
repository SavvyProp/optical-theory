"""Two row addresses in even/odd spatial modes. Both χ² triads evolve all six fields."""
import json,sys
from dataclasses import asdict,replace
from math import sqrt
from pathlib import Path
from itertools import product
import numpy as np
from scipy import fft
from tagged_dfg import (Setting,dfg,tt,ff,select_difference,native_amp,power,vac,attenuate,finite_native,
                        inverse_band,E0,DATA_RATIO,SOURCE_EFF,normalized)
from area import HERE,row_layout,selector_stride,GEOMETRIES
from multiplier_area import assess_floorplan
from packed import append


def modal_dfg(q,b,p,g,rk,imbalance=0.,detuning=0.):
    # In parity basis, dq_even=p_e b_e*+p_o b_o*, dq_odd=p_e b_o*+p_o b_e*;
    # all b and p derivatives follow the SAME Hermitian interaction. Orthogonal
    # (even±odd)/sqrt(2) diagonalizes the exact equal-coupling six-mode system.
    if imbalance or detuning:
        # Every coefficient occurs in all three derivatives of its triad.
        def rhs(z,pos):
            q,b,p=z
            a=(1+imbalance)*np.exp(1j*detuning*pos)
            h=(1-imbalance/2)*np.exp(-.5j*detuning*pos)
            c=(1+imbalance/2)*np.exp(.5j*detuning*pos)
            dq=np.stack((p[0]*b[0].conj()+a*p[1]*b[1].conj(),h*p[1]*b[0].conj()+c*p[0]*b[1].conj()))
            db=np.stack((p[0]*q[0].conj()+h*p[1]*q[1].conj(),a*p[1]*q[0].conj()+c*p[0]*q[1].conj()))
            dp=np.stack((-q[0]*b[0]-c.conjugate()*q[1]*b[1],-a.conjugate()*q[0]*b[1]-h.conjugate()*q[1]*b[0]))
            return tuple(g*v for v in (dq,db,dp))
        steps=max(rk,int(np.ceil(8*g*max(np.abs(q).max(),np.abs(b).max(),np.abs(p).max()))));dt=1/steps
        def inc(st,k,step):return tuple(a+step*b for a,b in zip(st,k))
        z=(q,b,p)
        for i in range(steps):
            aa=rhs(z,i*dt);bb=rhs(inc(z,aa,dt/2),(i+.5)*dt)
            cc=rhs(inc(z,bb,dt/2),(i+.5)*dt);dd=rhs(inc(z,cc,dt),(i+1)*dt)
            z=tuple(a+dt*(h+2*k+2*c+d)/6 for a,h,k,c,d in zip(z,aa,bb,cc,dd))
        return z
    def transform(z):return np.stack(((z[0]+z[1])/sqrt(2),(z[0]-z[1])/sqrt(2)))
    return tuple(transform(z) for z in dfg(tuple(transform(o) for o in (q,b,p)),sqrt(2)*g,rk))


def compile_pair(w,g,theta):
    n,v,nt=w.shape
    # Caller passes dense two-row target restricted to first N coefficients.
    allowed=np.any(w!=0,axis=(0,1))
    # At q_o=0 each eigenmode sees q_e/sqrt(2), so the desired ± field
    # transfer has coefficients θ(w_even ± w_odd). Inverse each on support.
    u=inverse_band(theta*(w[:,0]+w[:,1]),allowed,sqrt(2)*g,True)
    v=inverse_band(theta*(w[:,0]-w[:,1]),allowed,sqrt(2)*g,True)
    return np.stack(((u+v)/sqrt(2),(u-v)/sqrt(2)),axis=0)


def area(s,separate_modal_pump_routes=False):
    g=GEOMETRIES['nominal'];r=row_layout(s.width,s.group,packed_rows=2,amplifier_parallelism=s.amplifier_parallelism,output_guard_center=s.output_guard_center,passive_accumulator=s.passive_accumulator,
        resident_matrix_train=s.resident_matrix_train,shared_pump_path=s.shared_pump_path)
    floor=r['footprint'];parts=floor['devices'];delays=floor['passive_delays'];
    # Two narrow-band MZI chains (one per mode), separate WDM routing and mode
    # mux/demux at both guides. Native data queues carry just the even mode.
    levels=int(np.log2(selector_stride(s.width)))
    extras={'second_idler_selector_couplers':(2*levels,g.local_coupler_site_mm2),
            'second_idler_selector_phase_trims':(levels,g.registration_site_mm2/3),
            'additional_triplexers_for_second_mode':(4,g.wdm_site_mm2),
            'mode_conversion_mux_demux_prepared_pump_input_idler_and_native_handoff':(8,g.wdm_site_mm2),
            'read_odd_mode_dump':(1,g.monitor_dump_guard_site_mm2)}
    if s.group>1 and separate_modal_pump_routes:
        # Independent single-mode returns prevent differential spatial-mode
        # delay/scattering on a common spiral. Replicate both pump and tag
        # filtering/refill. A time-multiplexed train also duplicates its gates.
        extras['separate_modal_weight_and_tag_return_gates']=(2+2*int(s.resident_matrix_train and s.shared_pump_path),g.gate_length_mm*g.gate_site_width_mm)
        extras['separate_modal_weight_and_tag_filters']=(2,g.filter_site_mm2)
        extras['separate_modal_weight_and_tag_refill_couplers']=(2,g.local_coupler_site_mm2)
        delays['separate_modal_program_return_tracks']=dict(delays['resident_weight_and_tag_returns'])
    for key,(k,a) in extras.items():parts[key]=dict(count=k,site_mm2_each=a,all_sites_mm2=k*a)
    delays['second_selector_differential_arms']=dict(delays['individual_selector_differential_arms'])
    for k,rows in (('device_sites_mm2',parts),('passive_delay_sites_mm2',delays)):
        floor[k]=sum(v['all_sites_mm2'] for v in rows.values())
    subtotal=floor['device_sites_mm2']+floor['passive_delay_sites_mm2'];floor['access_routing_and_separation_mm2']=(g.routing_multiplier-1)*subtotal
    floor['photonic_allocation_including_bare_gain_dies_mm2']=g.routing_multiplier*subtotal
    return dict(full=assess_floorplan(floor),ledger=floor)


def stage(w,x,s,rng,noise,leak,imbalance=0.,detuning=0.):
    n=s.width;nt=s.samples_per_tooth*selector_stride(n);k=s.group;ng=len(x)//k;slots=n//2
    g=sqrt(.008*s.slope);t=s.input_tap;metres=.320*.299792458/2.2
    data_slots=1 if s.resident_matrix_train else k;weight_slots=slots if s.resident_matrix_train else 1
    dl=s.loop_db+(data_slots-1)*metres*s.data_extra_loss_db_m
    wl=s.pump_return_db+(weight_slots-1)*metres*s.pump_extra_loss_db_m+(.06 if s.resident_matrix_train and s.shared_pump_path else 0)
    v=10**(-dl/10);rt=10**(-wl/10)
    prog=np.zeros((slots,2,nt),complex);prog[:,:,:n]=w.conj().reshape(slots,2,n)
    prog=compile_pair(prog,g,s.write_angle)
    tag=np.zeros((1,2,nt),complex);tag[:,0,0]=1;tag[:,1,1]=1
    tag=compile_pair(tag,g,np.sinh(s.tag_angle))[:,0]
    phase=np.random.default_rng(s.matter_seed).normal(0,s.selector_phase_rms,(2,int(np.log2(selector_stride(n)))))
    H=np.prod((1+np.exp(1j*phase))/2,axis=1)*10**(-len(phase.T)*s.selector_db_per_level/20)
    tag*=H[:,None]/abs(H[:,None])
    r=sqrt(t/2)*s.write_angle*np.sinh(s.tag_angle)*np.mean(abs(H))
    cp=np.mean(np.cosh(g*abs(tt(tag[0]+tag[1])))+np.cosh(g*abs(tt(tag[0]-tag[1]))))/2
    gb=1/(v*cp**2);gf=10**(s.margin_db/10)/(r*s.output_guard_center)**2
    if s.passive_accumulator and gb>1:raise ValueError("The modal accumulator needs active gain")
    x0=np.zeros((ng,k,nt),complex)+vac((ng,k,nt),rng,noise);x0[...,:x.shape[1]]=x.reshape(ng,k,-1)*sqrt(E0*s.brightness)
    d=vac(x0.shape,rng,noise);store=np.stack(((x0+d)/sqrt(2),(x0-d)/sqrt(2)),-2)
    acc=np.zeros_like(x0)+vac(x0.shape,rng,noise);pw=n*s.brightness*E0*DATA_RATIO
    rails={k:0. for k in ('two_program_modes','two_tag_modes','input_gain','read_gain','output_gain')}
    odd_raw=[]
    for i in range(slots):
        row=prog[:,i];address=np.roll(tag,i*2,axis=-1)
        rails['two_program_modes']+=2*np.sum(abs(row)**2)*(1+(k-1)*(1-rt))/(k*SOURCE_EFF)
        rails['two_tag_modes']+=np.sum(abs(address)**2)*(1+(k-1)*(1-rt))/(k*SOURCE_EFF)
        pp=aa=None
        for u in range(k):
            if u==0:
                p=np.broadcast_to(row[:,None,None,:],(2,ng,2,nt))+vac((2,ng,2,nt),rng,noise)
                a=np.broadcast_to(address[:,None,:],(2,ng,nt))+vac((2,ng,nt),rng,noise)
            else:
                p=rt*pp+(1-rt)*row[:,None,None,:]+sqrt(1-rt**2)*vac(pp.shape,rng,noise)
                a=rt*aa+(1-rt)*address[:,None,:]+sqrt(1-rt**2)*vac(aa.shape,rng,noise)
            inp=store[:,u];d=vac(inp.shape,rng,noise);work=sqrt(t)*inp+sqrt(1-t)*d
            if i+1<slots:
                keep=attenuate(sqrt(1-t)*inp-sqrt(t)*d,v,rng,noise)
                store[:,u],charge=native_amp(keep,1/((1-t)*v),pw*(1-t)*v,rng,noise,two_periods=True,parallelism=s.amplifier_parallelism)
                rails['input_gain']+=charge/k
            empty=np.zeros_like(work)+vac(work.shape,rng,noise)
            q=np.stack((work,empty));b0=np.zeros_like(q)+vac(q.shape,rng,noise)
            _,b,pr=modal_dfg(tt(q),tt(b0),tt(p),g,s.steps,imbalance,detuning)
            b=np.stack([select_difference(b[j],s,rng,noise,phase[j]) for j in range(2)])
            pp=ff(pr);pp[...,n:]=vac(pp[...,n:].shape,rng,noise)
            native=acc[:,u];q=np.stack((native,np.zeros_like(native)+vac(native.shape,rng,noise)))
            y,_,ar=modal_dfg(tt(q),b,tt(a),g,s.steps,imbalance,detuning);y=ff(y);aa=ff(ar);aa[...,n:]=vac(aa[...,n:].shape,rng,noise)
            odd_raw.append(float(np.mean(power(y[1])/np.maximum(1e-14,power(y[0])+power(y[1])))))
            y=sqrt(1-leak)*y[0]+sqrt(leak)*y[1]
            if i+1<slots:
                y,charge=native_amp(attenuate(y,v,rng,noise),gb,(i+1)*2*s.brightness*E0*DATA_RATIO*r*r*v,rng,noise,parallelism=s.amplifier_parallelism)
                rails['read_gain']+=charge/k
            else:
                y,charge=native_amp(y,gf,pw*r*r,rng,noise,parallelism=s.amplifier_parallelism);rails['output_gain']+=charge/k
                y=finite_native(y,n,n,1,rng,noise,s.output_guard_center,s.native_margin_fraction)
            acc[:,u]=y
    return acc.reshape(-1,nt)/sqrt(E0*s.brightness),{k:float(v*1000/n**2) for k,v in rails.items()},max(odd_raw)


def trial(s,leak,imbalance=0.,detuning=0.,precorrect=False):
    rg=np.random.default_rng(s.matrix_seed);n=s.width;wg=rg.normal if s.matrix_class=='real_dense' else lambda size:rg.normal(size=size)+1j*rg.normal(size=size)
    ws=[normalized(wg(size=(n,n))) for _ in range(2)];x=(rg.uniform(-sqrt(3),sqrt(3),(s.group*s.groups,n))+1j*rg.uniform(-sqrt(3),sqrt(3),(s.group*s.groups,n)))/sqrt(2)
    if s.matrix_class=='rank_one':ws=[normalized(np.outer(rg.choice([-1.,1.],n),rg.normal(size=n))) for _ in ws]
    if s.matrix_class=='identity':ws=[np.eye(n) for _ in ws]
    if s.input_class in ('unit_one_hot','equal_power_one_hot'):
        rows=len(x);x=np.zeros_like(x);ix=rg.integers(n,size=rows)
        x[np.arange(rows),ix]=rg.choice([-1.,1.],rows)*(sqrt(n) if s.input_class=='equal_power_one_hot' else 1.)
    trains=[];programs=[]
    for w in ws:
        tr=(rg.normal(size=(s.group*2,n))+1j*rg.normal(size=(s.group*2,n)))/sqrt(2)
        tar=tr@w.T;program=w.astype(complex)
        if precorrect:
            # Measure two mode-dependent complex scalars on independent inputs.
            # Their common magnitude is left for the native gain control. Weight
            # comb amplitudes and pulse source energy reflect both corrections.
            for _ in range(2):
                yp,_,_=stage(program,tr,replace(s,margin_db=0),rg,False,leak,imbalance,detuning)
                alphas=np.array([np.vdot(tar[:,k::2],yp[:,k:n:2])/np.vdot(tar[:,k::2],tar[:,k::2]) for k in range(2)])
                common=np.sqrt(abs(alphas).prod());program[0::2]*=common/alphas[0];program[1::2]*=common/alphas[1]
        programs.append(program)
        pred,_,_=stage(program,tr,replace(s,margin_db=0),rg,False,leak,imbalance,detuning)
        gain=np.median(20*np.log10(abs(np.sum(pred[:,:n]*tar.conj(),axis=1)/power(tar))))
        trains.append(replace(s,margin_db=s.margin_db-gain))
    target=x@ws[0].T@ws[1].T;result={}
    for noisy in (False,True):
        rg=np.random.default_rng(s.waveform_seed);y=x+vac(x.shape,rg,noisy)/sqrt(s.brightness*E0);gains=[];rails=[];odds=[]
        for w,t,program in zip(ws,trains,programs):
            tar=y[:,:n]@w.T;y,r,o=stage(program,y,t,rg,noisy,leak,imbalance,detuning);rails.append(r);odds.append(o)
            gains.append(float(np.min(20*np.log10(abs(np.sum(y[:,:n]*tar.conj(),axis=1)/power(tar))))))
        native=np.linalg.norm(y[:,:n]-target)/np.linalg.norm(target);full=np.sqrt(native**2+(np.linalg.norm(y[:,n:])/np.linalg.norm(target))**2)
        if noisy:result.update(noisy_rms=native,full_packet_noisy_rms=full)
        else:result.update(mean_rms=native,full_packet_mean_rms=full,gain=min(gains),energy=[sum(r.values()) for r in rails],rails=rails,peak_odd_mode_power_fraction=odds)
    return result|dict(area=area(s)['full']['area_mm2'],config=asdict(s)|dict(calibrate_stage=True,calibration_samples=2*s.group,odd_power_leakage=leak,modal_overlap_error=imbalance,modal_detuning_rad=detuning,modal_gain_precompiled=precorrect,architecture='guided parity selected double DFG'))


if __name__=='__main__':
    f=HERE/'parity-validation.jsonl';done={json.dumps(r['config'],sort_keys=True) for r in map(json.loads,f.read_text().splitlines())} if f.exists() else set()
    for seed,cls in ((41677,'real_dense'),(89147,'complex_dense')):
        for k,n in ((1,32),(1,64),(4,32),(4,64)):
            for eta,fan,margin in ((1e-4,1,.16),(1e-4,2,.18),(1e-4,4,.20),(.005,4,.20),(.02,4,.20)):
                for bright,w,t in ((180000,.6,.4),(240000,.75,.53)):
                    s=Setting(width=n,group=k,groups=max(1,6//k),packed_rows=2,input_tap=.62,brightness=bright,write_angle=w,tag_angle=t,matrix_seed=seed,matrix_class=cls,
                              return_filter='release_only',output_guard_center=.55,native_margin_fraction=.125,amplifier_parallelism=fan,margin_db=margin)
                    key=json.dumps(asdict(s)|dict(odd_power_leakage=eta,architecture='guided parity selected double DFG'),sort_keys=True)
                    if key not in done:append(f,trial(s,eta))
