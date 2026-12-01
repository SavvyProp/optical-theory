"""Use one physical 2×2 add/drop switch per circulating FWM signal rail.

Finite coherent leftovers from a previous MVM enter the next independently
programmed two-stage cascade. A clearing slot can discharge them a second time.
"""

import argparse
import itertools
import json
import numpy as np

from dark_auxiliary_fwm import GEOMETRIES, HERE, relative
from dark_auxiliary_loaded import input_set, matrices, projection_db
from dark_auxiliary_search import assumptions, save
from dark_parallel_fwm import area, stage


def gate_area(n,c,returned):
    row=area(n,c,returned)
    g=GEOMETRIES["nominal"]
    signal_ports=2*c+1
    del row["device_sites_mm2"]["three_signal_add_drop_pairs_and_two_guard_gates"]
    del row["device_sites_mm2"]["extra_signal_add_drops"]
    row["device_sites_mm2"]["shared_add_drop_switches_and_two_guard_gates"]=(signal_ports+2)*g.gate_length_mm*g.gate_site_width_mm
    # One shorter active path requires an extra 4 mm of passive flight per rail.
    row["passive_delay_sites_mm2"]["passive_time_equalization_after_gate_removal"]=4*g.delay_track_pitch_mm*signal_ports*g.gate_length_mm/np.pi
    base=sum(row["device_sites_mm2"].values())+sum(row["passive_delay_sites_mm2"].values())
    row.update(area_mm2=g.routing_multiplier*base,extra_route_clearance_mm2=base*(g.routing_multiplier-1),
               switches=row["switches"]-signal_ports,
               gate_schedule="Cross on startup/terminal release and bar throughout intermediate visits. "
                             "One optional unpumped clearing slot per output vector group.")
    return row


def streams(a, er, clear, variable, count=6, streams=4):
    n,c=a.width,a.channels
    eps=10**(-er/20); through=np.sqrt(1-eps**2)
    carry=[None,None];errors=0.;reference=0.;minimum=np.inf
    energy=np.zeros(2);per=[];worst_residual=0.
    for rep in range(count):
        seed=a.seed+rep*37 if variable else a.seed
        ws=matrices(n,seed)
        rng=np.random.default_rng(a.seed+38279+rep)
        xs=input_set(rng,streams,n,a.complex)
        x=xs.copy();truth=xs@ws[0].T@ws[1].T
        group=[]
        for i,w in enumerate(ws):
            if getattr(a,"fixed_native_trims",None):
                trim=a.fixed_native_trims[i]["trim_db"]
            else:
                cal=input_set(np.random.default_rng(seed+7085),a.calibrate,n,a.complex)
                val,_=stage(w,cal,a,seed+294+i,gate_through=through)
                trim=float(a.trim_db-np.quantile(projection_db(val,cal@w.T),a.gain_quantile))
            desired=x@w.T
            y,ledger,raw=stage(w,x,a,seed+rep*817+2281+i,trim,i==0,
                                initial_fields=carry[i],return_fields=True,gate_through=through)
            # Use the coherent signal at the old guide exit, including
            # unselected sidebands. Apply the physical differential delay,
            # and a repeatable round-trip carrier phase from the new frame.
            slots=1+clear;nt=raw[0].shape[-1]
            mode=np.rint(np.fft.fftfreq(nt)*nt)+n//2
            rat=(eps*np.exp(1j*a.residual_phase))**slots
            q0,v0,b0=raw
            carry[i]=(rat*q0*np.exp(2j*np.pi*mode*slots/n),
                      rat*v0*np.exp(2j*np.pi*(mode-n+1)*slots/n),rat*b0)
            worst_residual=max(worst_residual,float(np.sqrt(np.mean(sum(np.sum(abs(z)**2)
                                                   for z in carry[i]))/np.sum(abs(q0)**2))))
            gains=projection_db(y,desired);minimum=min(minimum,min(gains))
            # If there is an extra clear lap, all nonlinear/control light
            # is extinguished. Price an upper estimate for maintaining those
            # residual signal fields at full nominal gain over that interval.
            extra_pj=0.
            if clear:
                old=np.mean(np.sum(abs(q0)**2+abs(v0)**2,axis=(0,2))+np.sum(abs(b0)**2,axis=1))
                extra_pj=eps**2*old*(1-10**(-a.loss_db/10))/.121
            charged=ledger["core_fj_mac"]+1000*extra_pj/n**2
            energy[i]+=charged;group.append(dict(minimum_gain_db=min(gains),core_fj_mac=charged,trim_db=trim))
            x=y
        errors+=np.sum(abs(x-truth)**2);reference+=np.sum(abs(truth)**2)
        per.append(dict(call=rep,seed=seed,paired_rms=relative(x,truth),local_stages=group))
    return dict(width=n,channels=c,area=gate_area(n,c,a.returned),trim_db=a.trim_db,
                extinction_db=er,extra_clearing_slots=clear,change_W_every_vector_group=variable,
                group_calls=count,independent_simulations=streams,seed=a.seed,complex_IQ=a.complex,
                minimum_sampled_projected_gain_db=minimum,native_two_stage_field_rms=float(np.sqrt(errors/reference)),
                core_stage_fj_mac=(energy/count).tolist(),worst_injected_prior_field_relative=worst_residual,
                tested_inputs_per_stage=count*streams,settings=vars(a),per_group=per,
                schedule_mvectors_s=1e6/(480.*(n//c+clear)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("timing","fresh","holdout","refine"))
    args=p.parse_args()
    if args.mode=="timing":
        seq=(dict(er=e,clear=k,phase=ph,margin=.21,iq=False,seed=261127,c=2,returned=False,variable=False)
             for e,k,ph in itertools.product((25.,40.),(0,1),(0.,np.pi/2)))
    elif args.mode=="fresh":
        seq=(dict(er=40.,clear=1,phase=.41,margin=t,iq=iq,seed=261127,c=c,returned=returned,variable=True)
             for t,iq,c,returned in itertools.product((.13,.22),(False,True),(1,2),(False,True)))
    elif args.mode=="refine":
        seq=(dict(er=40.,clear=1,phase=.41,margin=t,iq=False,seed=261127,c=2,returned=False,variable=True,bri=b,ref=r)
             for t,b,r in itertools.product((.12,.20),(.42,.48),(.8,1.15)))
    else:
        allrows=json.loads((HERE/"single-gate-fresh.json").read_text())["rows"]
        eligible=[r for r in allrows if r["area"]["area_mm2"]<50.]
        passing=[r for r in eligible if r["native_two_stage_field_rms"]<=.1 and r["minimum_sampled_projected_gain_db"]>=0]
        pick=(min(passing,key=lambda r:max(r["core_stage_fj_mac"])) if passing else
              min(eligible,key=lambda r:r["native_two_stage_field_rms"]+max(0.,-r["minimum_sampled_projected_gain_db"])/20))
        model=pick["settings"]
        seq=(dict(er=40.,clear=1,phase=ph,margin=pick["trim_db"],iq=iq,seed=seed,c=pick["channels"],
                  returned=model["returned"],variable=True)
             for ph,iq,seed in itertools.product((.1,.7),(False,True),(261133,261139)))
    out=HERE/f"single-gate-{args.mode}.json";doc=dict(complete=False,rows=[])
    for opts in seq:
        a=assumptions(width=64,channels=opts["c"],returned=opts["returned"],bright=opts.get("bri",.41),rf=opts.get("ref",.75),
                      trim_db=opts["margin"],seed=opts["seed"],complex=opts["iq"],crosstalk=.01,
                      gain_quantile=.35,calibrate=8,residual_phase=opts["phase"])
        row=streams(a,opts["er"],opts["clear"],opts["variable"],count=4,streams=3)
        doc["rows"].append(row);save(out,doc)
    doc["complete"]=True;save(out,doc)
