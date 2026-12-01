"""Calibrate loaded optical gain before unseen cascades, then propagate independent stages."""
import argparse,json
from math import sqrt,log
import numpy as np
from ordinary_diagonals import layout,flow
from serial_terminal import design
from nonlinear_compiler import iterate
from loaded_amplifier import Amplifier
from inverse_program import relative,PHOTON_PJ,SOA

def calibration_gain(n,g,bright,sat,cap,rho,nf,pre,desired,quantile):
    count,streams,nn=pre.shape
    def make(bias):
        dev=Amplifier(n,g,bright,sat,cap,rho,nf,1.,streams)
        delta=bias*np.log(10)/10
        dev.available=min(cap*np.log(10)/10,dev.available+delta)
        dev.state=np.minimum(dev.state+delta,dev.available)
        return dev
    def measure(bias):
        dev=make(bias);gains=[]
        for j in range(count):
            y,*_=dev.step(pre[j],np.random.default_rng(0),ase=False);t=desired[j]
            gains.extend((20*np.log10(abs(np.sum(y*t.conj(),axis=1)/np.sum(abs(t)**2,axis=1)))).tolist())
        return float(np.quantile(gains,quantile))
    lo,hi=0.,3.;low=measure(lo)
    if low>=0:return 0.,low,make
    if measure(hi)<0:return hi,measure(hi),make
    for _ in range(15):
        m=(hi+lo)/2
        if measure(m)<0:lo=m
        else:hi=m
    return hi,measure(hi),make

def test(n,k,l,db,bright,seed,sat,cap,rho,nf,profile,stages,calibrate,streams=5,calls=9):
    g0=10**(db/10);u,co=design(l,.65,3,.25,.08,.25,.3,groups=l);alpha=co.sum()/sqrt(l);gg=g0*alpha**2;rw=co*sqrt(l)/alpha
    fixed=np.sum(u*u)/.032;up=max(24,6*l+4);slope=4.
    rng=np.random.default_rng(np.random.SeedSequence([seed,n,817]));ws=rng.normal(size=(stages,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='orthogonal':ws=np.array([np.linalg.qr(w)[0] for w in ws])
    native=rng.uniform(-sqrt(3),sqrt(3),(calls,streams,n));cal_rng=np.random.default_rng(seed+9388);nr=np.random.default_rng(seed+737)
    xin=native.copy();target=native.copy();records=[]
    for stage,w in enumerate(ws):
        mk=lambda v:layout(v,k,l,gg,slope)
        cc,errs,_=iterate(w.astype(complex),w,lambda c:flow(mk(c),np.eye(n),gg,slope,rw,bright,'rotation')[0].T,14,4)
        p=mk(cc)
        def before(x):
            y,pump,_=flow(p,x.reshape(-1,n),gg,slope,rw,bright,'depleted');return y.reshape(x.shape)/sqrt(g0),pump
        val=cal_rng.uniform(-sqrt(3),sqrt(3),(6,streams,n));valtarget=val@w.T
        vp,_=before(val)
        b,q,maker=calibration_gain(n,g0,bright,sat,cap,rho,nf,vp,valtarget,.02)
        dev=maker(b if calibrate else 0.)
        prep,wp=before(xin);local=xin@w.T;target=target@w.T
        outgoing=[];bials=[];cost=[];leak=[]
        for j in range(calls):
            clean,noisy,ej,_,lk=dev.step(prep[j],nr)
            bials.extend((20*np.log10(abs(np.sum(clean*local[j].conj(),axis=1)/np.sum(abs(local[j])**2,axis=1)))).tolist())
            outgoing.append(noisy);cost.append(ej);leak.append(lk)
        xin=np.array(outgoing)
        # One fresh weight train per different stage, repeated over column batch
        # (analytic model). Fixed terminal remains shared across the sequence.
        remain_weight=.99*10**(-.8/10);remain_term=10**(-1.4/10)
        weight_charge=wp*(1+(calls-1)*(1-remain_weight))/calls/.25
        term_charge=fixed*((1+(calls*stages-1)*(1-remain_term))/(calls*stages))/.25
        records.append(dict(stage=stage+1,setting_bias_db=b if calibrate else 0.,nominal_precalibration_quantile_db=q,
            requested_device_pump_log_gain_db=dev.available*10/np.log(10),native_gain_db_quantiles=np.quantile(bials,[0,.02,.05,.5,.95,1]).tolist(),
            fraction_meeting_unit_projection=np.mean(np.array(bials)>=0),native_complex_cascade_rms=relative(xin,target),
            absolute_native_error_rms=np.sqrt(np.mean(abs(xin-target)**2)),ideal_native_target_rms=np.sqrt(np.mean(abs(target)**2)),
            raw_emitted_signal_amp_wall_pj=np.mean(cost),partial_shared_wall_fj_mac=(weight_charge+term_charge+np.mean(cost))*1e3/n**2,
            out_of_band_fraction=np.mean(leak),weight_optical_pj=wp))
    return dict(width=n,k=k,lanes=l,db=db,port_photons=bright,seed=seed,sat_pj=sat,maximum_small_signal_db=cap,
                retained_log_gain_between_columns=rho,noise_figure_db=nf,profile=profile,stages=stages,matched_calibration=calibrate,
                independent_calibration_columns=6*streams,evaluation_columns=calls*streams,records=records)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=48);p.add_argument('--stages',type=int,default=8);p.add_argument('--seeds',type=int,nargs='+',default=[101,117]);z=p.parse_args()
    for seed in z.seeds:
        for profile in ['orthogonal','dense']:
            for sat,cap,nf in [(3.,27.,3.01),(10.,27.,3.01),(3.,27.,5.)]:
                for calibrated in [True,False]:
                    print(json.dumps(test(z.width,2,2,25,100000,seed,sat,cap,.35,nf,profile,z.stages,calibrated),allow_nan=False),flush=True)
