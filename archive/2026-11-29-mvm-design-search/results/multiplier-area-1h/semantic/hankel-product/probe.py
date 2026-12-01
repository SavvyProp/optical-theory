"""Optimize real Hankel factors for independent W, then evaluate the archived FWM forward model."""
import argparse
import json
from math import ceil
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(ROOT/'archive/2026-11-25-mvm/notes'),str(ROOT/'results/multiplier-3h/post-window-width'),
              str(ROOT/'models')]
from hankel_product_viability import initial_factors
from hankel_product_forward import propagate
from hankel_product_energy import budget
from fourier64_footprint import GEOMETRIES, C_MM_PS, delay_site
from multiplier_area import assess_floorplan


def fit(w,depth,seed,iterations):
    n=len(w)
    ij=np.add.outer(np.arange(n),np.arange(n))
    counts=np.sqrt(np.bincount(ij.ravel()))
    start=initial_factors(seed,width=n,depth=depth)['perturbed']*counts
    def objective(z):
        factors=z.reshape(depth,-1)/counts
        mats=factors[:,ij]
        pre=[np.eye(n)]
        for mat in mats: pre.append(mat@pre[-1])
        diff=pre[-1]-w
        value=.5*np.sum(diff**2)/n
        adj=diff/n
        grad=np.empty_like(factors)
        for i in reversed(range(depth)):
            dm=adj@pre[i].T
            grad[i]=np.bincount(ij.ravel(),weights=dm.ravel())/counts
            adj=mats[i].T@adj
        return value,grad.ravel()
    sol=minimize(objective,start.ravel(),jac=True,method='L-BFGS-B',options=dict(
        maxiter=iterations,ftol=1e-14,gtol=3e-8,maxls=28,maxcor=15))
    taps=sol.x.reshape(depth,-1)/counts
    norms=np.linalg.norm(taps,axis=1)
    # This scalar gauge leaves the complete product invariant.
    taps*=np.exp(np.log(norms).mean())/norms[:,None]
    product=np.eye(n);prefix=[]
    for mat in taps[:,ij]:
        product=mat@product
        prefix.append(np.linalg.norm(product,2))
    return taps,dict(ideal_program_relative_rms=float(np.linalg.norm(product-w)/np.linalg.norm(w)),
                     iterations=int(sol.nit),evaluations=int(sol.nfev),peak_prefix_operator_norm=float(max(prefix)),
                     largest_tap=float(np.max(np.abs(taps))),gauge_balanced_tap_norm=float(np.linalg.norm(taps[0])))


def floor(geometry,lap_ps):
    g=GEOMETRIES[geometry]
    # A/B are selected before a common passive return, after separate-band damp and gain.
    def site(count,unit): return dict(count=count,site_mm2_each=unit,all_sites_mm2=count*unit)
    device={
        'FWM_21p2mm_active':site(1,21.2*g.nonlinear_site_width_mm),
        'add_drop_plus_band_gates':site(4,g.gate_length_mm*g.gate_site_width_mm),
        'two_band_gain_dies_and_native_extractor':site(3,g.soa_site_mm2),
        'A_B_bandpass':site(2,g.filter_site_mm2),
        'spectral_mux_demux_reservations':site(4,g.wdm_site_mm2),
        'monitor_termination_attachment':site(1,g.monitor_dump_guard_site_mm2),
        'carrier_trims':site(3,g.registration_site_mm2/3),
        'balanced_junctions':site(2,g.local_coupler_site_mm2),
    }
    # Conservative delay: subtract guide flight alone, leave uncredited flight in switches and WDM.
    length=(lap_ps-21.2*4.04/C_MM_PS)*C_MM_PS/2.2
    delays={'common_data_loop':dict(copies=1,passive_mm_each=length,
                                    all_sites_mm2=delay_site(length,g.delay_track_pitch_mm,g.delay_inner_radius_mm))}
    devices=sum(v['all_sites_mm2'] for v in device.values());delay=delays['common_data_loop']['all_sites_mm2']
    ledger=dict(devices=device,passive_delays=delays,device_sites_mm2=devices,passive_delay_sites_mm2=delay,
        access_routing_and_separation_mm2=(g.routing_multiplier-1)*(devices+delay),
        photonic_allocation_including_bare_gain_dies_mm2=g.routing_multiplier*(devices+delay))
    return dict(**assess_floorplan(ledger),ledger=ledger)


def run(a):
    n=a.width; depth=2*ceil((n//2+1)/2)+2*a.extra_pairs
    target=np.random.default_rng(a.seed).normal(size=(2,n,n))
    target/=np.linalg.norm(target,axis=2,keepdims=True)
    solver=fit
    if a.solver in ("gauss-newton","continuation"):
        from functools import partial
        from compile import fit as newton
        solver=partial(newton,continuation=a.solver=="continuation")
    programs=[solver(w,depth,a.seed+701+i,a.iterations) for i,w in enumerate(target)]
    rng=np.random.default_rng(a.seed+1301)
    x=rng.normal(size=(9,n));x/=np.linalg.norm(x,axis=1,keepdims=True)
    validation=rng.normal(size=(6,n));validation/=np.linalg.norm(validation,axis=1,keepdims=True)
    x=x.astype(complex)
    x[5:]*=np.exp(1j*rng.uniform(-np.pi,np.pi,size=x[5:].shape))
    x[7:]=np.eye(n)[:2]
    v=x.copy();errs=[];gains=[];scales=[]
    # Same circulating total pJ on a 40 ps packet as reported; archive normalizes fields to 20 ps.
    packet=.008*n*a.power_scale
    for w,(taps,_) in zip(target,programs):
        cal,_=propagate(taps,validation,8*n,24,packet/2,a.reference_w)
        want=validation@w.T
        alpha=float(np.vdot(cal,want).real/np.vdot(cal,cal).real)
        y,_=propagate(taps,v,8*n,24,packet/2,a.reference_w);y*=alpha
        wanted=v@w.T
        errs.append(float(np.linalg.norm(y-wanted)/np.linalg.norm(wanted)))
        gains.append(float(np.min(20*np.log10(np.abs(np.sum(y*wanted.conj(),axis=1)/np.sum(abs(wanted)**2,axis=1))))))
        scales.append(alpha);v=y
    expected=x@target[0].T@target[1].T
    # Pumps/reference are delivered each visit. At 25 GHz the optical time windows double
    # from the archive's 20 ps / 24 ps reference, so double just the corresponding source rails.
    _,_,noise,(ref,weight,signal,extract,_)=budget(n,depth,1,1,packet,.0625*n,0.,reference_w=a.reference_w,
                                                  weight_delivery_efficiency=.25)
    from hankel_displacement_energy import DC
    partial=(2*ref+2*weight+signal+extract)/DC*1000/n**2
    return dict(settings={k:v for k,v in vars(a).items() if k!='out'},visits=depth,
        geometry={g:floor(g,550.) for g in GEOMETRIES},ideal_fits=[p[1] for p in programs],
        illuminated_teeth=2*n-1,pump_span_thz=(2*n-2)*.025,reference_tones=1,
        serial_vectors_per_second=1e12/(depth*550),circulating_packet_pj=packet,
        scalar_field_calibration=scales,single_nonlinear_rms=errs,stage_min_projected_gain_db=gains,
        nonlinear_pair_rms=float(np.linalg.norm(v-expected)/np.linalg.norm(expected)),
        per_input_rms=(np.linalg.norm(v-expected,axis=1)/np.linalg.norm(expected,axis=1)).tolist(),
        balanced_factor_partial_fj_mac=partial,balanced_one_stage_added_rms_before_extraction=noise,
        scope='Fully streamed programmed factors, 21.2 mm FWM section, 550 ps data lap, one vector at a time. No local factor storage. The area includes local hybrid optics with archived site-width proxies and routed delay. The 25 GHz four-field runs use ideal A/B filtering, equal group velocities and separately trained scalar output corrections. Balanced-factor energy and noise are controls, not measured work on the fitted factors. Scalar extraction corrections, finite filters, ASE, DC bias, drift and drivers are absent from nonlinear field tests.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--width',type=int,default=32)
    p.add_argument('--solver',choices=['lbfgs','gauss-newton','continuation'],default='lbfgs');p.add_argument('--extra-pairs',type=int,default=0);p.add_argument('--iterations',type=int,default=350)
    p.add_argument('--seed',type=int,default=117);p.add_argument('--reference-w',type=float,default=.075)
    p.add_argument('--power-scale',type=float,default=1.);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=run(a);a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print([x['ideal_program_relative_rms'] for x in r['ideal_fits']],r['nonlinear_pair_rms'])
