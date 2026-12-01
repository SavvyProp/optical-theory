"""Share the accumulator, reference pulses and managed guide across two simultaneous FWM mask kernels."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import fft

from dark_auxiliary_fwm import C_MM_PS, GEOMETRIES, GROUP_INDEX, HERE, delay_site, floorplan, mask_program, relative
from dark_auxiliary_loaded import HNU_PJ, PORT_PJ, coupling, gaussian, input_set, matrices, projection_db
from dark_auxiliary_search import assumptions


def area(n, c, returned, geometry="nominal"):
    f=floorplan(n,25.,returned,geometry,signal_loss_db=2.)
    g=GEOMETRIES[geometry]
    devices=dict(f["device_sites_mm2"]);delays=dict(f["passive_delay_sites_mm2"])
    extra=c-1
    devices.update(extra_signal_add_drops=4*extra*g.gate_length_mm*g.gate_site_width_mm,
                   extra_two_signal_amplifiers=2*extra*g.soa_site_mm2,
                   extra_three_mode_add_and_drop_each=6*extra*g.wdm_site_mm2,
                   extra_two_signal_filters=2*extra*g.filter_site_mm2,
                   extra_input_couplers=extra*g.tree_site_mm2/7,
                   extra_signal_phase_trims=2*extra*g.registration_site_mm2,
                   extra_two_signed_interface_weight_phase_trims=2*extra*g.registration_site_mm2)
    mm=C_MM_PS/GROUP_INDEX
    length=480*mm-21.2-2*g.gate_length_mm-mm*40/n
    delays["extra_data_and_auxiliary_returns"]=2*extra*delay_site(length,g.delay_track_pitch_mm,g.delay_inner_radius_mm)
    delays["one_relative_input_delay_per_extra_copy"]=sum(delay_site(l*40/c*mm,g.delay_track_pitch_mm,g.delay_inner_radius_mm)
                                                          for l in range(1,c))
    total=(sum(devices.values())+sum(delays.values()))*g.routing_multiplier
    return dict(area_mm2=total, area_kind="conditional_assembly",geometry=geometry,
                device_sites_mm2=devices,passive_delay_sites_mm2=delays,
                extra_route_clearance_mm2=total-sum(devices.values())-sum(delays.values()),
                mode_channels_in_one_compute_path=3*c+3, seeded_weight_streams=c,
                programmable_frequency_values_per_visit=c*(2*n-1),distinct_shaped_carrier_frequencies=2*n-1,
                native_signal_rails=2*c+1,fixed_reference_tones=2,
                physical_signed_FWM_sections=3,switches=8+2*returned+4*extra,
                gain_dies=4+2*returned+2*extra,
                setting="The same shared FWM three-section path must implement simultaneous selective pair "
                "and Bragg manifolds for every channel on the same reference pair and common output. "
                "No individual-tooth paths. Broadband modal mux size proxies are conditional. "
                "Equal-input packet splitting, fixed relative delay and common cyclic guard assumed.")


def encounter(q, v, b, p, r, s, z, alpha, beta, a):
    """Propagate all occupied modal rails through the three signed nonlinear sections."""
    c, _, nt = q.shape
    fields=np.concatenate((fft.ifft(q)*nt,fft.ifft(v)*nt,(fft.ifft(b)*nt)[None],
                           fft.ifft(p)*nt,r[None],s[None]),axis=0)
    steps=max(4,int(np.ceil(a.accuracy*alpha*np.max(np.sum(abs(fields)**2,axis=0))*(.4+a.kerr))))
    steps=int(np.ceil(steps/4))*4;dt=1/steps
    half=10**(-a.guide_db/(40*steps))
    for i in range(steps):
        signed=-(1+a.kerr_imbalance) if steps//4<=i<3*steps//4 else 1.
        def rhs(y):
            A=y[:c];V=y[c:2*c];B=y[2*c];P=y[2*c+1:3*c+1];R=y[-2];S=y[-1]
            overlap=getattr(a,"cross_quartet",0.)
            if overlap and c>1:
                other=np.sum(P,axis=0,keepdims=True)-P
                pumped_B=P+overlap*other
                pumped_pair=P-overlap*other
            else:
                pumped_B=pumped_pair=P
            G=alpha*pumped_B*R.conj();F=beta*(1+a.mismatch)*pumped_pair*S*z
            ac=A.conj()*B;vc=V*B
            if overlap and c>1:
                pump_ac=ac+overlap*(np.sum(ac,axis=0,keepdims=True)-ac)
                pump_vc=vc-overlap*(np.sum(vc,axis=0,keepdims=True)-vc)
            else:
                pump_ac=ac;pump_vc=vc
            d=np.concatenate((-G.conj()*B,F*B.conj(),
                              np.sum(G*A+F*V.conj(),axis=0,keepdims=True),
                              -alpha*R*pump_ac-beta*(1+a.mismatch)*S.conj()*pump_vc*z.conj(),
                              alpha*np.sum(pumped_B*ac.conj(),axis=0,keepdims=True),
                              -beta*(1+a.mismatch)*np.sum(pumped_pair.conj()*vc*z.conj(),axis=0,keepdims=True)))
            spur=getattr(a,"reference_pair_leakage",0.)
            if spur:
                if getattr(a,"reference_pair_echo",False):
                    spur*=signed
                # R and S sum to twice the native center. A residual
                # spatial overlap can drive the occupied A rails and B
                # even without the shaped P envelope. Include depletion on
                # both references using the same conjugate Hamiltonian.
                F_rs=spur*beta*R*S*z
                d[:c]+=F_rs*B.conj()
                d[2*c]+=F_rs*np.sum(A.conj(),axis=0)
                product=np.sum(A*B*z.conj(),axis=0)
                d[-2]-=spur*beta*S.conj()*product
                d[-1]-=spur*beta*R.conj()*product
            if a.kerr:
                powers=abs(y)**2
                d+=1j*.5*alpha*a.kerr*signed*(2*powers.sum(axis=0)-powers)*y
            return d
        fields*=half
        k1=rhs(fields);k2=rhs(fields+dt*k1/2);k3=rhs(fields+dt*k2/2);k4=rhs(fields+dt*k3)
        fields+=dt*(k1+2*k2+2*k3+k4)/6;fields*=half
        if i+1 in (steps//4,3*steps//4): fields*=10**(-a.interface_db/20)
    return fft.fft(fields)/nt


def stage(w,x,a,seed,trim=0.,fresh_input=False,*,initial_fields=None,return_fields=False,
          gate_through=1.):
    n=len(w);c=a.channels;m=n//c
    if n%c:
        raise ValueError("Native width must be divisible by parallel channels")
    nt=a.pad*n;batch=len(x)
    rng=np.random.default_rng(seed)
    mode=np.rint(fft.fftfreq(nt)*nt).astype(int);native=(np.arange(n)-n//2)%nt
    pump_idx=np.arange(1-n,n)%nt
    z=np.exp(2j*np.pi*(n-1-2*(n//2))*np.arange(nt)/nt)
    advance=np.exp(2j*np.pi*(mode+n//2)/n)
    advance_v=advance*np.exp(-2j*np.pi*(n-1)/n)
    scale=np.sqrt(PORT_PJ*a.bright)
    alpha,beta=coupling(25.,1.)
    h=mask_program(w,9).reshape((c,m,-1))*np.sqrt(c)
    rt=.99*10**(-a.reference_db/10) if a.returned else 0.
    common=getattr(a,"common_field_return",0.)
    common_guide=10**(-(a.guide_db+2*a.interface_db)/20)
    refill_scale=(1-common*np.sqrt(rt)*common_guide)/np.sqrt(1-common**2)
    reference_charge_factor=refill_scale**2 if common else 1-rt
    er=a.rf*np.sqrt((np.sum(abs(h)**2)/(alpha**2*.25)) /
                    ((1+(m-1)*reference_charge_factor)*(1+(alpha/beta)**2)/.4))
    es=(alpha/beta)**2*er
    q=np.zeros((c,batch,nt),complex)
    offsets=np.exp(2j*np.pi*np.arange(c)[:,None]*np.arange(n)/c)
    q[:,:,native]=offsets[:,None,:]*x[None,:,:]*scale*gate_through/np.sqrt(c)
    v=np.zeros_like(q); b=np.zeros((batch,nt),complex)
    if a.noise:
        q+=gaussian(rng,q.shape,.5*HNU_PJ*(1 if fresh_input else 1-a.bright/c))
        v+=gaussian(rng,v.shape,.5*HNU_PJ); b+=gaussian(rng,b.shape,.5*HNU_PJ)
    if initial_fields is not None:
        previous_q,previous_v,previous_b=initial_fields
        q+=previous_q;v+=previous_v;b+=previous_b
    previous_r=np.zeros(batch,complex);previous_s=np.zeros(batch,complex)
    total_loss=10**(-a.loss_db/10)
    active=10**(-(a.guide_db+2*a.interface_db)/10)
    if active<total_loss: raise ValueError("Loss site inconsistency")
    passive=total_loss/active
    charges=dict(program=0.,fixed_references=0.,inline_amplifiers=0.)
    worst_outside=0.
    for k in range(m):
        p=np.zeros_like(q)
        p0=h[:,k]/(alpha*np.sqrt(er))
        p[:,:,pump_idx]=p0[:,None,:]
        charges["program"]+=np.sum(abs(p0)**2)/.25
        r=np.ones_like(b)*np.sqrt(er);s=np.ones_like(b)*np.sqrt(es)
        if common:
            if k:
                phase=getattr(a,"reference_phase_offset",0.)
                r[:]=(common*np.sqrt(rt)*previous_r[:,None]*np.exp(1j*phase)
                      +np.sqrt(1-common**2)*refill_scale*np.sqrt(er))
                s[:]=(common*np.sqrt(rt)*previous_s[:,None]*np.exp(-1j*phase)
                      +np.sqrt(1-common**2)*refill_scale*np.sqrt(es))
                charges["fixed_references"]+=refill_scale**2*(er+es)/.4
            else:
                charges["fixed_references"]+=(er+es)/.4
        else:
            charges["fixed_references"]+=np.mean(np.maximum(0.,er-rt*abs(previous_r)**2)+np.maximum(0.,es-rt*abs(previous_s)**2))/.4
        if a.pump_noise:
            p+=gaussian(rng,p.shape,.5*HNU_PJ)
            r_noise=gaussian(rng,r.shape,.5*HNU_PJ)
            s_noise=gaussian(rng,s.shape,.5*HNU_PJ)
            if common and k:
                r_noise[:,0]*=np.sqrt(1-common**2*rt)
                s_noise[:,0]*=np.sqrt(1-common**2*rt)
            r+=fft.ifft(r_noise)*nt;s+=fft.ifft(s_noise)*nt
        if c>1 and a.crosstalk:
            # A unitary power-conserving mixer of adjacent programmed spatial
            # modes; A/V/B remain distinguishable in this crosstalk sensitivity.
            for l in range(0,c-1,2):
                p[l],p[l+1]=(np.cos(a.crosstalk)*p[l]+1j*np.sin(a.crosstalk)*p[l+1],
                             1j*np.sin(a.crosstalk)*p[l]+np.cos(a.crosstalk)*p[l+1])
        freq=encounter(q,v,b,p,r,s,z,alpha,beta,a)
        q,v,b=freq[:c],freq[c:2*c],freq[2*c]
        pp=freq[2*c+1:3*c+1]
        worst_outside=max(worst_outside,float(np.max(1-np.sum(abs(pp[:,:,pump_idx])**2,axis=2)/np.sum(abs(pp)**2,axis=2))))
        previous_r=freq[-2,:,0];previous_s=freq[-1,:,0]
        if k+1<m:
            pwr=np.mean(np.sum((2-1/n)*(abs(q)**2+abs(v)**2),axis=(0,2))+np.sum(abs(b)**2,axis=1))
            charges["inline_amplifiers"]+=(1/total_loss-1)*passive*pwr/.121
            q*=advance/np.sqrt(active);v*=advance_v/np.sqrt(active);b/=np.sqrt(active)
            if a.noise:
                for rail in (q,v,b):
                    rail+=gaussian(rng,rail.shape,HNU_PJ*(1/total_loss-1))
    raw=gate_through*b[:,native]/scale
    e=gate_through**2*np.sum(abs(b[:,native])**2,axis=1)
    g0=min(10**(a.gain_cap_db/10),10**(trim/10)/a.bright)
    gain=g0/(1+(g0-1)*e/a.sat_pj)
    y=raw*np.sqrt(a.bright*gain[:,None])
    charges["output_amplifier"]=np.mean((gain-1)*e)/.121
    if a.noise:y+=gaussian(rng,y.shape,HNU_PJ*np.maximum(gain[:,None]-1,0.)/PORT_PJ)
    stats=dict(core_fj_mac=sum(charges.values())*1000/n**2,
                  rails_fj_mac={k:v*1000/n**2 for k,v in charges.items()},
                  max_pump_fraction_outside_band=worst_outside)
    if return_fields:
        return y,stats,(q,v,b)
    return y,stats


def evaluate(a, stage_fn=stage):
    w1,w2=matrices(a.width,a.seed)
    val=input_set(np.random.default_rng(a.seed+920),a.calibrate,a.width,a.complex)
    trims=[]
    for i,w in enumerate((w1,w2)):
        yc,_=stage_fn(w,val,a,a.seed+i+135)
        trims.append(float(a.trim_db-np.median(projection_db(yc,val@w.T))))
    x=input_set(np.random.default_rng(a.seed+23),a.inputs,a.width,a.complex)
    y,c1=stage_fn(w1,x,a,a.seed+717,trims[0],True)
    z,c2=stage_fn(w2,y,a,a.seed+833,trims[1])
    count=a.width//a.channels
    return dict(native_two_stage_field_rms=relative(z,x@w1.T@w2.T),
                minimum_projected_local_gain_db=min(min(projection_db(y,x@w1.T)),min(projection_db(z,y@w2.T))),
                per_stage_fj_mac=[c1["core_fj_mac"],c2["core_fj_mac"]], per_stage_energy=[c1,c2],
                physical_laps_per_vector=count, calculated_vector_rate_million_s=1e6/(480*count),
                simultaneous_programmable_teeth_count=a.channels*(2*a.width-1),
                one_native_vector_useful_real_macs=a.width**2,settings=vars(a),native_gain_trim_db=trims,
                floorplan=area(a.width,a.channels,a.returned))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channels",type=int,required=True);p.add_argument("--width",type=int,default=64)
    p.add_argument("--bright",type=float,default=.43);p.add_argument("--rf",type=float,default=.6)
    p.add_argument("--trim",type=float,default=.18);p.add_argument("--calibrate",type=int,default=6)
    p.add_argument("--inputs",type=int,default=8);p.add_argument("--seed",type=int,default=261127)
    p.add_argument("--direct",action="store_true");p.add_argument("--complex",action="store_true")
    p.add_argument("--leakage",type=float,default=.01);p.add_argument("--out",type=Path,required=True)
    t=p.parse_args()
    a=assumptions(width=t.width,channels=t.channels,bright=t.bright,rf=t.rf,trim_db=t.trim,seed=t.seed,
                  calibrate=t.calibrate,inputs=t.inputs,returned=not t.direct,complex=t.complex,crosstalk=t.leakage)
    row=evaluate(a)
    t.out.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print(row["native_two_stage_field_rms"],row["minimum_projected_local_gain_db"],row["per_stage_fj_mac"],row["floorplan"]["area_mm2"])
