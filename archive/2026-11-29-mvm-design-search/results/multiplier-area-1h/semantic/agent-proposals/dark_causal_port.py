"""Cascade an isolated, causal, bandwidth-limited optical port and carry its full residual field."""

import argparse
import itertools
import numpy as np
from scipy import fft

from dark_auxiliary_fwm import GEOMETRIES, HERE, relative
from dark_auxiliary_loaded import input_set, matrices, projection_db
from dark_auxiliary_search import assumptions, save
from dark_finite_guard import layout, stage


def port(n, pad, order, edge, departure_db, transition_ps):
    nt=n*pad;frame=8*nt
    native=(np.arange(n)-n//2)%nt
    # Frequency in cycles per 40 ps native symbol. The ring ladder is
    # centered half a tooth below the envelope carrier for even n.
    f=fft.fftfreq(frame)*nt+.5
    poles=np.exp(1j*np.pi*(2*np.arange(order)+order+1)/(2*order))
    cutoff=edge*n/2
    transfer=np.prod(-poles)/np.prod(1j*f[:,None]/cutoff-poles,axis=1)
    center_delay=-np.real(np.sum(1/poles))/(2*np.pi*cutoff)
    transfer*=np.exp(2j*np.pi*(f-.5)*center_delay)*10**(-departure_db/20)
    time=(np.arange(nt)+.5)*40/nt
    # Output EO selector centers its switching transitions on the intended
    # 40 ps boundary. The two outer half-transitions are rejected.
    edge_gate=np.sin(np.pi/2*np.clip(.5+np.minimum(time,40-time)/transition_ps,0.,1.))
    def filt(s):
        pulse=fft.ifft(s)*nt
        data=np.zeros((*s.shape[:-1],frame),complex);data[...,nt:2*nt]=pulse
        out=fft.ifft(fft.fft(data)*transfer)
        return fft.fft(out[...,nt:2*nt]*edge_gate)/nt
    eye=np.zeros((n,nt),complex);eye[:,native]=np.eye(n)
    transfer_native=filt(eye)[:,native].T
    return filt,transfer_native,center_delay*40


def unused_coefficients(w, filt, pad, ridge):
    """Use off-native output rows in the existing 2N-1 program on each column."""
    n=len(w);nt=n*pad;shifts=np.arange(1-n,n)
    native=(np.arange(n)-n//2)%nt
    optical=filt(np.eye(nt)).T
    table=np.zeros((2*n-1,n),complex);discarded=0.;norm=0.
    for j in range(n):
        k=(j-n//2+shifts)%nt
        target=np.zeros(nt,complex);target[native]=w[:,j]
        K=optical[:,k]
        column=np.linalg.solve(K.conj().T@K+ridge*np.eye(len(k)),K.conj().T@target)
        table[:,j]=column
        discarded+=np.sum(abs(column[~np.isin(k,native)])**2)
        norm+=np.sum(abs(column)**2)
    masks=fft.fft(table,axis=1).T/n
    quant=max(abs(masks.real).max(),abs(masks.imag).max())/255
    masks=quant*(np.rint(masks.real/quant)+1j*np.rint(masks.imag/quant))
    return masks,discarded/norm,np.sqrt(norm)/np.linalg.norm(w)


def check(opts):
    a=assumptions(width=opts['width'],channels=opts.get("channels",2),common_field_return=.65,returned=True,
                  edge_ps=1.5,recombiner_db=.03,bright=.45,rf=opts.get("rf",.7),trim_db=opts.get("trim_db",.15),
                  crosstalk=.01,reference_pair_leakage=.01,cross_quartet=.01,
                  interlap_reference_echo=True,inputs=6,calibrate=6)
    n=a.width;filt,K,delay=port(n,a.pad,opts['order'],opts['edge'],.25,1.5)
    native=(np.arange(n)-n//2)%(n*a.pad);seed=opts['seed'];r=np.random.default_rng(seed+1)
    w=matrices(n,seed)
    if opts["complex_weights"]:
        w=(w+1j*matrices(n,seed+3))/np.sqrt(2)
    programs=np.array([np.linalg.solve(K,wi) for wi in w]) if opts['compile'] else w
    custom=[None,None];off_native=[];new_ratio=[]
    if "ridge" in opts:
        for i,wi in enumerate(w):
            custom[i],unused,ratio=unused_coefficients(wi,filt,a.pad,opts["ridge"])
            off_native.append(unused);new_ratio.append(ratio)
    a.optical_filter=filt
    a.gain_before_filter=opts.get("gain_before_filter",False)
    a.native_photon_scale=opts.get("native_photon_scale",1.)
    # The first and second stage use independent calibration vectors on
    # each actual prepared matrix. Fix the trim before held-out vectors.
    val=input_set(r,opts.get("calibration_vectors",6),n,True);x=input_set(r,opts.get("heldout_vectors",6),n,True);trims=[]
    for i,wi in enumerate(programs):
        a.prescribed_masks=custom[i]
        yc,_=stage(wi,val,a,seed+12+i)
        native_val=val[:,native] if val.shape[1]==n*a.pad else val
        trims.append(float(a.trim_db-np.quantile(projection_db(yc[:,native],native_val@w[i].T),opts.get("gain_quantile",.5))))
        if not i and opts.get("calibrate_pair",False):
            val,_=stage(wi,val,a,seed+17,trims[0],True)
    a.prescribed_masks=custom[0]
    y,e1=stage(programs[0],x,a,seed+39,trims[0],True)
    a.prescribed_masks=custom[1]
    z,e2=stage(programs[1],y,a,seed+41,trims[1])
    target=x@w[0].T@w[1].T
    full_target=np.zeros_like(z);full_target[:,native]=target
    other=np.ones(z.shape[-1],bool);other[native]=False
    g=GEOMETRIES["nominal"];area=layout(a);d=area['device_sites_mm2']
    # Replace the reserved single terminal filter with p individual
    # coupled resonator sites and charge an extra output timed selector.
    # One resonance uses a filtered-mode area proxy rather than a custom die.
    d["four_signal_and_output_band_filters"]-=g.filter_site_mm2
    d["terminal_coupled_filter_resonances"]=opts['order']*g.filter_site_mm2
    d["terminal_40ps_output_window_switch"]=g.gate_length_mm*g.gate_site_width_mm
    area["switches"]+=1
    base=sum(d.values())+sum(area["passive_delay_sites_mm2"].values())
    area.update(area_mm2=base*g.routing_multiplier,extra_route_clearance_mm2=base*(g.routing_multiplier-1))
    return dict(settings=opts,area=area,terminal_delay_ps=delay,
                terminal_native_condition_number=np.linalg.cond(K),native_preemphasis_norm_ratio=np.mean(new_ratio) if new_ratio else np.linalg.norm(programs)/np.linalg.norm(w),
                fractions_programmed_power_in_previously_unused_rows=off_native,
                native_two_stage_field_rms=relative(z[:,native],target),full_two_stage_field_rms=relative(z,full_target),
                fraction_emitted_power_outside_native_each_stage=[np.sum(abs(t[:,other])**2)/np.sum(abs(t)**2) for t in (y,z)],
                sampled_minimum_local_gain_db=min(min(projection_db(y[:,native],x@w[0].T)),
                                                  min(projection_db(z[:,native],y[:,native]@w[1].T))),
                core_stage_fj_mac=[e1["core_fj_mac"],e2["core_fj_mac"]],
                gain_trims_db=trims,
                assumptions="Analog Butterworth transfer on an 8-symbol zero-padded field, 0.25 dB passband loss, 1.5 ps gated center sample and two independent complex I/Q matrix stages. All emitted modes from stage one seed stage two. Resonator dispersion, integrated realization and bounded inactive-slot leakage remain conditional.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("shape","loaded","holdout","preamp","narrow","new_holdout","width32",
                                     "small","calibration32","small_holdout","unused32","unused64","unused_holdout","trained32","independent32",
                                     "photons24","photons32","photon_holdout","margin14","margin17"));mode=parser.parse_args().mode
    if mode=="shape":
        rows=[]
        for n,p,fac in itertools.product((32,64),(2,4,8),(1.,1.05,1.2)):
            f,K,delay=port(n,4,p,fac,.25,1.5);x=np.zeros((n,n*4),complex)
            idx=(np.arange(n)-n//2)%(n*4);x[:,idx]=np.eye(n)
            out=f(x);spec=np.linalg.svd(K,compute_uv=False)
            rows.append(dict(width=n,order=p,cutoff_ratio=fac,delay_ps=delay,singular_min=spec.min(),singular_max=spec.max(),
                             ideal_direct_rms=relative(out[:,idx],np.eye(n)),
                             out_of_band_energy_fraction=1-np.sum(abs(out[:,idx])**2)/np.sum(abs(out)**2)))
        save(HERE/"causal-port-shape.json",dict(rows=rows,complete=True));raise SystemExit
    if mode=="loaded":
        cases=(dict(order=p,edge=e,compile=invert,seed=261127,width=64,complex_weights=False)
               for p,e,invert in itertools.product((2,4,8),(1.,1.2),(False,True)))
    elif mode in ("preamp","narrow"):
        choices=((2,4,8),(.82,1.,1.2)) if mode=="preamp" else ((1,2,3),(.65,.75,.9))
        cases=(dict(order=p,edge=e,compile=True,seed=261127,width=64,
                    complex_weights=False,gain_before_filter=True)
               for p,e in itertools.product(*choices))
    elif mode=="width32":
        cases=(dict(order=2,edge=1.,compile=True,seed=s,width=32,channels=c,trim_db=t,
                    complex_weights=True,gain_before_filter=True)
               for s,c,t in itertools.product((261161,261167,261169),(1,2),(.22,.29)))
    elif mode in ("small","calibration32"):
        widths=(16,24) if mode=="small" else (32,)
        rates=(1.,1.3) if mode=="small" else (.9,1.1,1.3)
        cases=(dict(order=2,edge=e,compile=True,seed=261179,width=n,channels=c,trim_db=t,
                    complex_weights=True,gain_before_filter=True,calibration_vectors=16,
                    heldout_vectors=12,gain_quantile=.1)
               for n,c,e,t in itertools.product(widths,(1,2),rates,(.03,.11)))
    elif mode in ("unused32","unused64"):
        n=32 if mode=="unused32" else 64
        cases=(dict(order=2,edge=e,compile=True,seed=261179,width=n,channels=1 if n==32 else 2,
                    trim_db=t,complex_weights=True,gain_before_filter=True,calibration_vectors=12,
                    heldout_vectors=10,gain_quantile=.1,ridge=pen)
               for e,t,pen in itertools.product((.95,1.15),(.04,.13),(.0002,.015)))
    elif mode=="trained32":
        cases=(dict(order=2,edge=1.15,compile=True,seed=261179,width=32,channels=1,
                    trim_db=t,complex_weights=True,gain_before_filter=True,calibration_vectors=24,
                    heldout_vectors=16,gain_quantile=q,ridge=.0002,calibrate_pair=pair)
               for t,q,pair in itertools.product((.10,.17,.22),(.02,.12),(False,True)))
    elif mode in ("margin14","margin17"):
        import json
        frozen=json.loads((HERE/"causal-port-independent32.json").read_text())["rows"][0]["settings"]
        cases=({**frozen,"trim_db":.14 if mode=="margin14" else .17,"seed":s,"complex_weights":iq}
               for s,iq in itertools.product((261193,261197,261199),(False,True)))
    elif mode in ("photons24","photons32"):
        n=24 if mode=="photons24" else 32
        cases=(dict(order=2,edge=1.15,compile=True,seed=261179,width=n,channels=1,rf=f,
                    trim_db=t,complex_weights=True,gain_before_filter=True,calibration_vectors=12,
                    heldout_vectors=10,gain_quantile=.08,ridge=.005,calibrate_pair=True,native_photon_scale=powr)
               for t,f,powr in itertools.product((.05,.13),(.55,.7),(1.7,2.7)))
    elif mode=="photon_holdout":
        import json
        selected=[]
        for name in ("photons24","photons32"):
            rows=json.loads((HERE/f"causal-port-{name}.json").read_text())["rows"]
            selected.append(max(rows,key=lambda v:min((.10-v["full_two_stage_field_rms"])/.01,
                                                       v["sampled_minimum_local_gain_db"]/.10)))
        cases=({**v["settings"],"seed":s,"complex_weights":cw}
               for v,s,cw in itertools.product(selected,(261181,261187,261191),(False,True)))
    elif mode=="independent32":
        import json
        rows=json.loads((HERE/"causal-port-trained32.json").read_text())["rows"]
        selected=[]
        for pair in (False,True):
            prior=[r for r in rows if r["settings"]["calibrate_pair"]==pair]
            # Reserve precision and gain margin on both sides to preserve the
            # same optical settings under fresh matrices and independent inputs.
            chosen=max(prior,key=lambda v:min((.10-v["full_two_stage_field_rms"])/.01,
                                               v["sampled_minimum_local_gain_db"]/.10))
            selected.append(chosen)
        cases=({**v["settings"],"seed":s,"complex_weights":cw}
               for v,s,cw in itertools.product(selected,(261181,261187,261191),(False,True)))
    elif mode=="unused_holdout":
        import json
        chosen=[]
        for name in ("unused32","unused64"):
            prior=json.loads((HERE/f"causal-port-{name}.json").read_text())["rows"]
            good=[v for v in prior if v["full_two_stage_field_rms"]<=.10 and v["sampled_minimum_local_gain_db"]>=0]
            chosen.append(min(good,key=lambda v:max(v["core_stage_fj_mac"])) if good else min(prior,key=lambda v:v["full_two_stage_field_rms"]+max(0.,-v["sampled_minimum_local_gain_db"])/20))
        cases=({**v["settings"],"seed":s,"complex_weights":cw}
               for v,s,cw in itertools.product(chosen,(261181,261187,261191),(False,True)))
    elif mode=="small_holdout":
        import json
        prior=[v for name in ("small","calibration32") for v in json.loads((HERE/f"causal-port-{name}.json").read_text())["rows"]]
        selected=[]
        for n in (16,24,32):
            pts=[v for v in prior if v["settings"]["width"]==n and v["area"]["area_mm2"]<50]
            good=[v for v in pts if v["full_two_stage_field_rms"]<=.10 and v["sampled_minimum_local_gain_db"]>=0]
            chosen=min(good,key=lambda v:max(v["core_stage_fj_mac"])) if good else min(pts,key=lambda v:v["full_two_stage_field_rms"]+max(0.,-v["sampled_minimum_local_gain_db"])/20)
            selected.append(chosen)
        cases=({**v["settings"],"seed":s,"complex_weights":cw}
               for v,s,cw in itertools.product(selected,(261181,261187,261191),(False,True)))
    else:
        import json
        files=("preamp","narrow") if mode=="new_holdout" else ("loaded",)
        prior=[r for name in files for r in json.loads((HERE/f"causal-port-{name}.json").read_text())['rows']]
        best=min(prior,key=lambda v:v["full_two_stage_field_rms"]+max(0.,-v["sampled_minimum_local_gain_db"])/20)
        cases=({**best["settings"],"seed":s,"complex_weights":cw}
               for s,cw in itertools.product((261139,261151,261153),(False,True)))
    path=HERE/f"causal-port-{mode}.json";doc=dict(complete=False,rows=[])
    for case in cases:
        doc["rows"].append(check(case));save(path,doc)
    doc["complete"]=True;save(path,doc)
