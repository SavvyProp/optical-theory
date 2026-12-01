"""Keep a single FWM mask resident across K independent vectors, then replace it.

The control retains the same K-column signal queue and supplies every mask
directly. The physical variant returns the actual band-limited depleted pump
after every encounter and adds a fresh coherent replica at a passive coupler.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import fft

from dark_auxiliary_fwm import C_MM_PS, GROUP_INDEX, GEOMETRIES, HERE, delay_site, mask_program
from dark_auxiliary_loaded import HNU_PJ, PORT_PJ, coupling, gaussian
from dark_auxiliary_search import assumptions, save
from dark_parallel_fwm import area, encounter, evaluate


def queue_area(a):
    n,c,K=a.width,a.channels,a.columns_per_mask
    g=GEOMETRIES["nominal"];mm=C_MM_PS/GROUP_INDEX
    base=area(n,c,a.returned)
    devices=dict(base["device_sites_mm2"]);delays=dict(base["passive_delay_sites_mm2"])
    def reserve(ps):
        return delay_site(ps*mm-21.2-2*g.gate_length_mm,g.delay_track_pitch_mm,g.delay_inner_radius_mm)
    # Existing source mask ports and mode-selective compound multiplexers stay.
    # One gated, filtered pump hop with one coherent coupler per program stream.
    if a.field_return:
        devices["mask_load_or_return_selectors"]=c*g.gate_length_mm*g.gate_site_width_mm
        devices["mask_filters"]=c*g.filter_site_mm2
        devices["mask_injection_couplers"]=c*g.local_coupler_site_mm2
        devices["mask_scalar_phase_trims"]=c*g.registration_site_mm2
        delays["program_pump_single_slot_returns"]=c*delay_site(480*mm-21.2-g.gate_length_mm,g.delay_track_pitch_mm,g.delay_inner_radius_mm)
    delays["longer_signal_queue_reservation"]=(2*c+1)*(reserve(K*480.)-reserve(480.))
    source=sum(devices.values())+sum(delays.values())
    base.update(device_sites_mm2=devices,passive_delay_sites_mm2=delays,area_mm2=source*g.routing_multiplier,
                extra_route_clearance_mm2=source*(g.routing_multiplier-1),
                switches=base["switches"]+int(a.field_return>0)*c,
                outer_delay_ns=.480*K,columns_per_matrix_group=K,shaped_pump_returns=c*int(a.field_return>0),
                mask_bank="One repeated pulse per stream for K distinct columns; no N-packet ring.")
    return base


def stage(w, x, a, seed, trim=0., fresh_input=False):
    n,c,K=len(w),a.channels,a.columns_per_mask;m=n//c;nt=a.pad*n
    count=len(x)
    if n%c or count%K:
        raise ValueError("Both calibration and test counts must contain full K-column groups.")
    groups=count//K
    idx=(np.arange(n)-n//2)%nt;ip=np.arange(1-n,n)%nt
    mode=np.rint(fft.fftfreq(nt)*nt).astype(int)
    z=np.exp(2j*np.pi*(n-1-2*(n//2))*np.arange(nt)/nt)
    dq=np.exp(2j*np.pi*(mode+n//2)/n);dv=dq*np.exp(-2j*np.pi*(n-1)/n)
    rng=np.random.default_rng(seed);alpha,beta=coupling(25.,1.)
    prog=mask_program(w,9).reshape(c,m,-1)*np.sqrt(c)
    scale=np.sqrt(PORT_PJ*a.bright)
    arr=np.zeros((c,count,nt),complex);aux=np.zeros_like(arr);output=np.zeros((count,nt),complex)
    arr[:,:,idx]=x[None]*scale/np.sqrt(c)*np.exp(2j*np.pi*np.arange(c)[:,None,None]*np.arange(n)/c)
    if a.noise:
        arr+=gaussian(rng,arr.shape,.5*HNU_PJ*(1 if fresh_input else 1-a.bright/c))
        aux+=gaussian(rng,aux.shape,.5*HNU_PJ);output+=gaussian(rng,output.shape,.5*HNU_PJ)
    active_db=a.guide_db+2*a.interface_db
    active=10**(-active_db/10)
    # The delay queue contains (K−1) extra 480 ps laps of passive flight.
    # In the baseline design the reference uses independent 0.8 dB post-guide return.
    added_mm=(K-1)*480*C_MM_PS/GROUP_INDEX
    loss=10**(-(a.loss_db+a.delay_db_m*added_mm/1000)/10)
    passive=loss/active
    rt=.99*10**(-a.reference_db/10) if a.returned else 0.
    retain=a.field_return
    mode_return=10**(-a.program_return_db/20)
    mix=np.sqrt(1-retain**2)
    # Scalar correction for deterministic linear guide/interface attenuation.
    # Residual spectral distortions left by actual columns propagate forward.
    refill=(1-retain*mode_return*np.sqrt(active))/mix
    payment=(1+(K-1)*refill**2)/K
    # R,S may warm over all K*m actual successive visits even when W changes.
    typical_reference=(1+(K*m-1)*(1-rt*active))/K
    er=a.rf*np.sqrt(payment*np.sum(abs(prog)**2)/(alpha**2*.25) /
                    (typical_reference*(1+(alpha/beta)**2)/.4))
    es=(alpha/beta)**2*er
    last_r=np.zeros(groups,complex);last_s=np.zeros(groups,complex)
    charges=dict(supplied_weight=0.,fixed_references=0.,signal_queue_restoration=0.)
    worst_res=0.;error_sum=0.;error_n=0;max_pulse_energy=0.
    for m_i in range(m):
        p0=prog[:,m_i]/(alpha*np.sqrt(er))
        previous_pump=np.zeros((c,groups,len(ip)),complex)
        norm=np.sum(abs(p0)**2)
        for j in range(K):
            src=slice(j,None,K);q=arr[:,src];v=aux[:,src];b=output[src]
            p=np.zeros((c,groups,nt),complex)
            if j==0 or not retain:
                p[:,:,ip]=p0[:,None]
                charges["supplied_weight"]+=float(norm)/(.25*K)
            else:
                p[:,:,ip]=retain*mode_return*previous_pump+mix*refill*p0[:,None]
                charges["supplied_weight"]+=float(norm)*refill**2/(.25*K)
                err=np.sum(abs(p[:,:,ip]-p0[:,None])**2)/(groups*norm)
                error_sum+=err;error_n+=1;worst_res=max(worst_res,np.sqrt(err))
            charges["fixed_references"]+=np.mean(np.maximum(0.,er-rt*abs(last_r)**2)+np.maximum(0.,es-rt*abs(last_s)**2))/(.4*K)
            r=np.ones_like(b)*np.sqrt(er);s=np.ones_like(b)*np.sqrt(es)
            if a.pump_noise:
                # At a cold load initialize one vacuum per sampled mode.
                # On a resident read, noise within ip includes the attenuated
                # previous pulse and fresh coupler/loss vacuum. Rejected bins
                # replenish from vacuum on every filter pass.
                pv=gaussian(rng,p.shape,.5*HNU_PJ)
                if j and retain:
                    pv[:,:,ip]*=np.sqrt(1-(retain*mode_return)**2)
                p+=pv
                r+=fft.ifft(gaussian(rng,r.shape,.5*HNU_PJ))*nt
                s+=fft.ifft(gaussian(rng,s.shape,.5*HNU_PJ))*nt
            if c>1 and a.crosstalk:
                for l in range(0,c-1,2):
                    p[l],p[l+1]=(np.cos(a.crosstalk)*p[l]+1j*np.sin(a.crosstalk)*p[l+1],
                                 1j*np.sin(a.crosstalk)*p[l]+np.cos(a.crosstalk)*p[l+1])
            f=encounter(q,v,b,p,r,s,z,alpha,beta,a)
            q,v,b=f[:c],f[c:2*c],f[2*c]
            previous_pump=f[2*c+1:3*c+1][:,:,ip]
            last_r=f[-2,:,0];last_s=f[-1,:,0]
            if m_i+1<m:
                pw=np.mean(np.sum((2-1/n)*(abs(q)**2+abs(v)**2),axis=(0,2))+np.sum(abs(b)**2,axis=1))
                charges["signal_queue_restoration"]+=(1/loss-1)*passive*pw/(.121*K)
                q*=dq/np.sqrt(active);v*=dv/np.sqrt(active);b/=np.sqrt(active)
                if a.noise:
                    for rail in (q,v,b):
                        rail+=gaussian(rng,rail.shape,HNU_PJ*(1/loss-1))
            arr[:,src]=q;aux[:,src]=v;output[src]=b
            max_pulse_energy=max(max_pulse_energy,float(pw) if m_i+1<m else 0.)
    raw=output[:,idx]
    energy=np.sum(abs(raw)**2,axis=1)
    g0=min(10**(a.gain_cap_db/10),10**(trim/10)/a.bright)
    gain=g0/(1+(g0-1)*energy/a.sat_pj)
    y=raw/scale*np.sqrt(a.bright*gain[:,None])
    charges["native_amp"]=np.mean((gain-1)*energy)/.121
    if a.noise:y+=gaussian(rng,y.shape,HNU_PJ*np.maximum(gain[:,None]-1,0.)/PORT_PJ)
    return y,dict(core_fj_mac=sum(charges.values())*1000/n**2,
                  rails_fj_mac={k:v*1000/n**2 for k,v in charges.items()},
                  worst_reused_mask_relative_rms=worst_res,
                  rms_reused_mask=float(np.sqrt(error_sum/max(1,error_n))),extra_queue_length_m=added_mm/1000,
                  extra_queue_db=a.delay_db_m*added_mm/1000,highest_total_signal_rail_pj=max_pulse_energy)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("explore","holdout","tolerance","loss","direct"))
    args=p.parse_args()
    import itertools
    if args.mode=="explore":
        cases=(dict(channels=c,columns_per_mask=k,field_return=f,returned=r)
               for c,k,f,r in itertools.product((1,2),(2,4),(.0,.65,.83),(False,True)))
    elif args.mode=="direct":
        cases=(dict(channels=c,columns_per_mask=k,field_return=0.,returned=False,
                    seed=261129,trim_db=t)
               for c,k,t in itertools.product((1,2),(1,2),(.18,.26)))
    else:
        rows=json.loads((HERE/"stationary-explore.json").read_text())["rows"]
        available=[r for r in rows if r["settings"]["field_return"] and r["floorplan"]["area_mm2"]<100.]
        passing=[r for r in available if r["native_two_stage_field_rms"]<=.10 and r["minimum_projected_local_gain_db"]>=0.]
        pick=(min(passing,key=lambda r:max(r["per_stage_fj_mac"])) if passing else
              min(available,key=lambda r:r["native_two_stage_field_rms"]+max(0.,-r["minimum_projected_local_gain_db"])/20))
        base={k:pick["settings"][k] for k in ("channels","columns_per_mask","field_return","returned")}
        if args.mode=="holdout":
            cases=({**base,"seed":seed,"inputs":16,"calibrate":12,"complex":iq}
                   for seed,iq in itertools.product((261129,261131,261133),(False,True)))
        elif args.mode=="tolerance":
            cases=({**base,"rf":r,"bright":b,"trim_db":t}
                   for r,b,t in itertools.product((.5,.9),(.27,.45),(.12,.25)))
        else:
            cases=({**base,"delay_db_m":d,"program_return_db":p}
                   for d,p in itertools.product((.5,2.,5.),(.1,.8,1.5)))
    path=HERE/f"stationary-{args.mode}.json";record=dict(rows=[],complete=False)
    for update in cases:
        a=assumptions(**{"width":64,"bright":.40,"rf":.65,"crosstalk":.01,"program_return_db":.3,
                         "delay_db_m":2.,"trim_db":.20,"inputs":8,"calibrate":8,**update})
        row=evaluate(a,stage)
        row["floorplan"]=queue_area(a)
        row["group_latency_ns"]=.480*a.columns_per_mask*(a.width//a.channels)
        record["rows"].append(row);save(path,record)
    record["complete"]=True;save(path,record)
