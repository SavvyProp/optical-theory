"""Raw optical W columns to an ordinary-diagonal pump program with temporal FFT."""
import json,math
from math import sqrt,pi
import numpy as np
from ordinary_diagonals import layout,flow
from serial_terminal import design
from inverse_program import PHOTON_PJ,PUMP_PHOTON_FJ,PORT_PHOTONS,COUPLING,SOA,sampled_noise,relative
from grouped_circular_stress import to_time,depleted
from resident_pump_energy import PumpRead,MVMCall,ReturnPath,evaluate

def radix(n):
    if n==1:return []
    r=next(i for i in range(2,n+1) if n%i==0)
    return [r]+radix(n//r)
def four(a):
    n=len(a)
    if n==1:return a
    r=radix(n)[0];m=n//r;j=np.arange(n)
    child=[four(a[i::r]) for i in range(r)]
    out=sum(child[i][j%m]*np.exp(2j*pi*i*j/n)[:,None] for i in range(r))/sqrt(r)
    return out
def check(w):
    n=len(w);a=np.zeros((n,2*n-1),complex);i,j=np.indices((n,n));a[j,i-j+n-1]=w
    z=four(a)/sqrt(n);np.testing.assert_allclose(z,np.fft.ifft(a,axis=0),atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(four(a)),np.linalg.norm(w),rtol=1e-12)
    return z
def trial(n,k,l,db,br,seed,pre,stage_db,scale,calls,seqdrop,loader_type,slope=4.,ctrlslope=4.,cols=16,profile='dense'):
    g0=10**(db/10);uf,c=design(l,.65,3,.25,.08,.25,.3,groups=l);a=c.sum()/sqrt(l);rw=c*sqrt(l)/a;g=g0*a*a;fixed=sum(uf*uf)/(.008*slope)
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='correlated':ws=.3*ws+.7*ws[:,:1,:];ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));truth=x@ws[0].T@ws[1].T;remain=.99*10**(-.8/10)
    total=1+sum((1-remain)*10**(j*seqdrop/10) for j in range(1,calls))
    cost_sig=PHOTON_PJ;cost_out=PUMP_PHOTON_FJ/1000;cost_control=cost_out-cost_sig
    trans=.80;theta=np.arcsin(sqrt(trans));sl_load=.008*ctrlslope*cost_control/COUPLING**2
    control_photons=theta**2/(COUPLING**2*sl_load);control_opt=control_photons*cost_control*n
    rawloss=stage_db*len(radix(n))+pre;eff=10**(-rawloss/10)
    h=math.ceil(n/(k*l));preem=10**(.5*(h-1)/20)
    bscale=scale*k*sqrt(l/n)/(sqrt(g*slope)*COUPLING)*preem
    # A passive guard builder must at least provide the measured integrated
    # extension energy; allocating an entire extra guard at peak is not imposed.
    def weights(w):
        conv=check(w)
        direct=layout(w*scale,k,l,g,slope)
        _,wp,_=flow(direct,np.eye(n)[:1],g,slope,rw,br,'weak')
        body=sum(np.sum(abs(z)**2) for z,_ in direct)*cost_out
        gratio=wp/body
        photons=total*bscale*bscale*gratio/eff
        ctrl=0.;inputenergy=photons*np.sum(abs(w)**2)*cost_out
        distortion=0.;raw=w
        if loader_type=='common_native_input':
            photons/=trans;inputenergy=photons*np.sum(abs(w)**2)*cost_sig
            ns=12*n;wt=to_time(w.T,ns)*sqrt(photons);z=depleted(wt,np.full(ns,sqrt(control_photons)),np.zeros_like(wt),sl_load,16)[1]
            raw=np.fft.fft(z,axis=1)[:,:n].T/ns/sqrt(photons*trans)
            distortion=relative(raw,w);ctrl=control_opt
        elif loader_type!='staggered_pump_band':raise ValueError(loader_type)
        return layout(raw*scale,k,l,g,slope),inputenergy,ctrl,distortion,wp
    stuff=list(map(weights,ws));ps=[r[0] for r in stuff]
    y=flow(ps[0],x,g,slope,rw,br,'depleted')[0];nr=np.random.default_rng(seed+2289);sn=sqrt(PORT_PHOTONS/br)
    z=flow(ps[1],y+sampled_noise(nr,y.shape,g0)*sn,g,slope,rw,br,'depleted')[0]+sampled_noise(nr,y.shape,g0)*sn
    raw,ctrl=stuff[0][1:3]
    sig=n*br*PHOTON_PJ*(1-1/g0)/SOA
    term=evaluate((MVMCall(i,n*n,sig,(PumpRead('end',0,fixed,1.),)) for i in range(17)),{'end':ReturnPath(1.4)})['wall_fj_per_mac']
    # Independent matrix stream issues N fixed translation tones per new W,
    # credited with nominal 0.8 dB complete return across 17 different W.
    # For one W serving all 17 columns charge the full first finite load.
    cf=(1+16*(1-.99*10**(-.8/10)))/17 if calls==1 else 1.
    fj=term+(raw+cf*ctrl)/.25*1000/(n*n*calls)
    return dict(n=n,k=k,l=l,db=db,brightness=br,seed=seed,profile=profile,slope=slope,loader_type=loader_type,loader_slope=ctrlslope,matrix_call_count=calls,
                raw_mask_global_scale=scale,fft_radices=radix(n),assumed_loss_per_radix_layer_db=stage_db,additional_single_pass_router_db=pre,raw_loading_insertion_db=rawloss,
                first_weight_input_optical_pj=raw,fixed_translation_train_optical_pj_cold=ctrl,translation_input_relative_distortion=[r[3] for r in stuff],
                delivered_matrix_program_pj=stuff[0][4],stored_replenishment_supply_multiple_of_one_load=total,extra_seed_store_db_per_ns=seqdrop,
                noisy_pair=relative(z,truth),charged_complete_fj=fj,source_teeth=l*(2*n-1),source_span_thz=((3*l-1)*n-2)*.025,
                raw_input_weight_teeth_each=n,raw_input_sequential_columns_per_W=n,input_weight_width_40ps_frames_min_ports_at_1g=math.ceil(n*40/(1000*calls)),
                compute_visits=sum(len(t) for t,_ in ps[0]),terminal_visits=3*l,weight_translation_visits_per_new_W=n if ctrl else 0,core_guides=k+1,
                extra_nonlinear_loader_guides=int(ctrl>0),conditional_native_port=True)
if __name__=='__main__':
    for n,k,l in [(48,2,2),(32,2,1),(64,4,1)]:
        for typ in ['staggered_pump_band','common_native_input']:
            for seed in [101,159]:
                for db,br,scale in [(25,100000,1.15),(28,150000,1.1),(30,250000,1.075),(33,400000,1.05)]:
                    for calls in [1,17]:
                        for loss in [.4,1.]:
                            print(json.dumps(trial(n,k,l,db,br,seed,.6,loss,scale,calls,.05,typ),allow_nan=False),flush=True)
