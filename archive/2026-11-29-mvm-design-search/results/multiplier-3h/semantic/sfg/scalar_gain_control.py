"""One scalar optical-energy pilot for a causal gain-restoring MVM port."""
import json,math
from math import sqrt
import numpy as np
from integrated_native import Stage
from loaded_amplifier import Amplifier
from inverse_program import PHOTON_PJ,SOA,relative

class MeteredAmp:
    def __init__(self,n,ga,br,sat,cap,rho,nf,streams,fb,mean_energy,coef,tap,latency_ns,dbcm,margin,slew):
        self.n=n;self.ga=ga;self.b=br;self.sat=sat;self.rho=rho;self.streams=streams;self.decoder=fb
        self.dev=Amplifier(n,ga,br,sat,cap,rho,nf,1.,streams);self.cap=cap*np.log(10)/10
        self.mean=mean_energy;self.coef=coef;self.tap=tap if fb else 0.;self.det=.75;self.slew=slew*np.log(10)/10
        self.delay=10**(-(latency_ns*1000*.0299792458/2.2*dbcm)/10) if fb else 1.
        self.margin=margin;self.pumped=0.;self.dump=0.;self.photons=[];self.cycles=0
        self.initial=np.mean(self.dev.state)*self.sat/SOA
    def step(self,x,rng):
        self.cycles+=1
        energy=np.sum(abs(x)**2,axis=1)*self.b*PHOTON_PJ;prev=self.dev.state.copy();tap=self.tap
        if self.decoder:
            counts=rng.poisson(tap*self.det*energy/PHOTON_PJ);self.photons.extend(counts.tolist())
            estimate=(counts+.5)*PHOTON_PJ/(tap*self.det)
            desired=self.ga*np.exp(self.coef[0]+self.coef[1]*np.log(estimate/self.mean))*10**(self.margin/10)
            frac=(1-tap)*self.delay;en=np.maximum(estimate*frac/self.sat,1e-18);nom=desired*estimate/self.sat
            command=np.minimum(self.cap,np.log(np.expm1(nom)/np.expm1(en)))
            movement=np.clip(command-prev,-self.slew,self.slew);self.dev.state=np.minimum(self.cap,prev+movement)
            self.pumped+=np.mean(np.maximum(0.,movement))*self.sat/SOA;self.dump+=np.mean(np.maximum(0.,-movement))*self.sat
        else:frac=1.
        before=self.dev.state.copy();clean,noisy,diff,gain,leak=self.dev.step(x*sqrt(frac),rng)
        # Transition energy follows the actual inversion reservoir for every
        # full pulse, including upward decisions and finite natural recovery.
        # Infer per-stream extracted energies from the internal gain update.
        post=(self.dev.state-(1-self.rho)*self.dev.available)/self.rho
        recovered=self.dev.state-post
        self.pumped+=np.mean(np.maximum(recovered,0.))*self.sat/SOA
        self.dump+=np.mean(np.maximum(-recovered,0.))*self.sat
        return clean,noisy,diff
def candidate(n,k,l,tm,db,br,seed,fb,tap,latency,loss,margin,slew,reg=1.,sl=4.,calls=17,streams=3,stage_factory=Stage):
    rg=np.random.default_rng(np.random.SeedSequence([seed,n]));w=rg.normal(size=(2,n,n));w/=np.linalg.norm(w,axis=2,keepdims=True)
    xs=rg.uniform(-sqrt(3),sqrt(3),(calls,streams,n));nr=np.random.default_rng(seed+597);trrng=np.random.default_rng(seed+354);ga=10**(db/10)
    st=[];amps=[];coeff=[];rawcal=[];powercal=[];sat=10.;cap=db+3
    for j in range(2):
        s=stage_factory(w[j],k,l,tm,db,br,sl,.65,loss,40.,.03,streams,seed+547*j)
        avg=s.train(trrng.uniform(-sqrt(3),sqrt(3),(24,n)))
        val=trrng.uniform(-sqrt(3),sqrt(3),(10,streams,n));actual=np.concatenate([s.before(v) for v in val]);ideal=(val@w[j].T).reshape(-1,n)
        en=np.sum(abs(actual)**2,axis=1)*br*PHOTON_PJ
        scale=abs(np.sum(actual.conj()*ideal,axis=1)/np.sum(abs(actual)**2,axis=1))**2
        mean=np.mean(en);design=np.column_stack((np.ones(len(en)),np.log(en/mean)))
        cf=np.linalg.solve(design.T@design+np.diag([0.,reg]),design.T@np.log(scale/ga));cf[1]=np.clip(cf[1],-.1,.1)
        if fb=='energy_only':cf[1]=0.
        amp=MeteredAmp(n,ga,br,sat,cap,.35,3.01,streams,fb!='off',mean,cf,tap,latency,loss,margin,slew)
        if fb=='off':
            amp.dev.available=min(amp.cap,amp.dev.available+cf[0]+margin*np.log(10)/10)
            amp.dev.state=np.minimum(amp.cap,amp.dev.state+cf[0]+margin*np.log(10)/10)
            amp.initial=np.mean(amp.dev.state)*sat/SOA
        s.reset();s.current.mean=avg;st.append(s);amps.append(amp);coeff.append(cf.tolist())
    err=ref=0.;gains=[[],[]];em=[0.,0.]
    for x in xs:
        goal=x@w[0].T@w[1].T;z=x
        for j,s in enumerate(st):
            target=z@w[j].T;pre=s.before(z);clean,z,de=amps[j].step(pre,nr);em[j]+=de
            gains[j].extend((20*np.log10(abs(np.sum(clean*target.conj(),axis=1)/np.sum(abs(target)**2,axis=1)))).tolist())
        err+=np.sum(abs(z-goal)**2);ref+=np.sum(abs(goal)**2)
    rails=[];f=1000/(calls*n*n)
    for s,a,pe in zip(st,amps,em):
        opt=(s.paid+s.term.charge)/.25*f;amp=a.pumped*f
        rails.append(dict(weight=s.paid/.25*f,terminal=s.term.charge/.25*f,charge_to_replenish_amplifier_inversion=amp,
                          emitted_signal_energy_amplifier_check=pe*f,temporary_pump_rail_cold_start=a.initial*f,
                          mean_amplifier_optical_dump_pj=a.dump/calls,with_one_pj_control_per_vector=opt+amp+(int(fb!='off')*1000/(n*n)),
                          warm_optical_total=opt+amp,freshW_warm_optical_total=(s.cold+s.term.charge)/.25*f+amp,
                          finite_17_cold_amp_optical_total=opt+amp+a.initial*f,mean_meter_detected_photons=(np.mean(a.photons) if a.photons else None)))
    return dict(n=n,k=k,l=l,tm=tm,db=db,brightness=br,slope=sl,seed=seed,control=fb,tap=tap,latency_ns=latency,delay_loss_db_cm=loss,per_vector_gain_slew_cap_db=slew,
                additional_target_gain_margin_db=margin,heldout_training_coefficients=coeff,stage_rails_fj=rails,noisy_native_pair=sqrt(err/ref),
                heldout_projected_gain_db_quantiles=[np.quantile(g,[0,.05,.5,.95,1]).tolist() for g in gains],detector_quantum_efficiency=.75,
                calls=calls,streams=streams,pretrained_on_columns=30,installed_nonlinear_guides=k+1,extra_scalar_photodetectors=int(fb!='off'),signal_wdm_receivers=0,
                source_teeth=l*(2*n-1),span_thz=((3*l-1)*n-2)*.025,compute_visits=n//l,terminal_visits=l*tm)
if __name__=='__main__':
    for n,k,l,tm,db,br in [(48,2,2,4,25,100000),(72,6,1,2,27,150000)]:
        for seed in [101,159,261126]:
            for form,tap,delay,margin,slew in [('off',0,0,.14,.5),('energy_only',.01,.35,.14,.5),('calibrated',.01,.35,.14,.5),('calibrated',.03,.35,.14,1.),
                                             ('calibrated',.01,1.,.20,.5),('calibrated',.03,1.,.2,1.)]:
                print(json.dumps(candidate(n,k,l,tm,db,br,seed,form,tap,delay,.03,margin,slew),allow_nan=False),flush=True)
