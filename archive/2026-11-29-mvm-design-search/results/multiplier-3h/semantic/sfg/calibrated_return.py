"""Pre-correct the expected exiting weight waveform before coherent replenishment."""
import argparse,json
from math import sqrt
import numpy as np
from ordinary_diagonals import flow,layout
from nonlinear_compiler import iterate
from packed_reservoir import Bank
from version_displacement import overlap_coupler
from serial_terminal import design
from inverse_program import PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,relative,sampled_noise
from grouped_circular_stress import depleted
from resident_pump_energy import PumpRead,MVMCall,ReturnPath,evaluate

class ControlledBank(Bank):
    def __init__(self,*args,controller,learn=False,period=0,known_delay=False):
        super().__init__(*args);self.mean={};self.controller=controller;self.learn=learn;self.period=period;self.known_delay=known_delay;self.calls=0
    def reset(self):
        super().reset();self.calls+=1
        if self.period and (self.calls-1)%self.period==0:self.store.clear()
    def __call__(self,d,target,c,slope,mode):
        j=self.slot;self.slot+=1;nom=np.vdot(target,target).real
        if j not in self.store or self.learn:
            inc=np.broadcast_to(target,d.shape);cost=nom;u=0.
        else:
            old=self.mean[j] if self.controller=='mean' else target
            if self.known_delay:old=self.phase_path(old[None,:])[0]
            u,phase=overlap_coupler(old,target,self.r) if self.u<0 else (self.u,1.)
            drive=(target-u*self.r*phase*old)/sqrt(1-u*u)
            inc=u*self.r*phase*self.phase_path(self.store[j])+sqrt(1-u*u)*drive
            cost=np.vdot(drive,drive).real
        data,gen=depleted(d,inc,c,slope,12)
        back,_=depleted(np.broadcast_to(inc,d.shape),d,c,slope,12);ret=self.project(back)
        self.store[j]=ret
        if self.learn:self.mean[j]=np.mean(ret,axis=0)
        self.total+=np.array([nom,cost,nom*u,np.sum(abs(inc-target)**2)/len(d),0.,0.,0.])*PUMP_PHOTON_FJ/(1000*self.ns)
        return data,gen

def panel(n,k,l,db,bright,seed,settings,calls=17,streams=5,traincols=24):
    g0=10**(db/10);u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);alpha=c.sum()/sqrt(l);rw=c*sqrt(l)/alpha;g=g0*alpha**2;slope=4.;up=max(24,6*l+4)
    fixed=sum(u*u)/.032;rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(calls,streams,n));cal=np.random.default_rng(seed+4331).uniform(-sqrt(3),sqrt(3),(2,traincols,n))
    def fit(w):
        mk=lambda b:layout(b,k,l,g,slope)
        z,_,_=iterate(w.astype(complex),w,lambda b:flow(mk(b),np.eye(n),g,slope,rw,bright,'rotation')[0].T,15,4)
        return mk(z)
    programs=list(map(fit,ws));indices=np.concatenate([np.arange(2*n-1)+3*j*n for j in range(l)])
    def new_banks(ctrl,coupler,tau,reset,known,learn):
        bs=[ControlledBank(n,l,up,.8,'-.5' if coupler=='adaptive' else coupler,tau,0.,0.,np.random.default_rng(seed+i),controller=ctrl,learn=learn,period=reset,known_delay=known) for i in [0,1]]
        for b in bs:b.indices=indices
        return bs
    trainers=new_banks('mean','matched',0.,0,False,True)
    for j,b in enumerate(trainers):
        b.reset();flow(programs[j],cal[j],g,slope,rw,bright,'depleted',up=up,device=b)
    price_signal=n*bright*PHOTON_PJ*(1-1/g0)/SOA
    fixed_cost=evaluate((MVMCall(j,n*n,price_signal,(PumpRead('end',0,fixed,1.),)) for j in range(calls)),{'end':ReturnPath(1.4)})['wall_fj_per_mac']
    out=[]
    for ctrl,coupler,tau,period,known in settings:
        bs=new_banks(ctrl,coupler,tau,period,known,False);nr=np.random.default_rng(seed+733)
        for j,b in enumerate(bs):b.mean=trainers[j].mean
        weight=0.;fresh=0.;over=[];err=0.;norm=0.;seq=[];gains=[]
        for i,col in enumerate(x):
            z=col
            for j,b in enumerate(bs):
                b.reset();z,_,_=flow(programs[j],z,g,slope,rw,bright,'depleted',up=up,device=b)
                z+=sampled_noise(nr,z.shape,g0)*sqrt(PORT_PHOTONS/bright)
                if j==0:
                    nom,added,uc,dist,*_=b.total;fresh=nom;weight+=added;over.append(sqrt(dist/nom));gains.append(uc/nom)
            target=col@ws[0].T@ws[1].T;norm+=np.sum(abs(target)**2);err+=np.sum(abs(z-target)**2);seq.append(relative(z,target))
        out.append(dict(controller=ctrl,coupler=coupler,uncorrected_path_delay_ps=tau,known_delay_in_template=known,reset_period=period,
                        same17_fj=fixed_cost+weight/.25/calls*1000/n**2,fresh_W_shared_terminal_fj=fixed_cost+fresh/.25*1000/n**2,
                        all_cols_noisy_pair=sqrt(err/norm),per_call_pair=seq,per_call_pump_field_error=over,
                        mean_return_coupler=np.mean(gains[1:]),calibration_if_measured_cold_weight_fj_per_useful_mac=traincols*fresh/.25/calls*1000/n**2))
    return dict(width=n,k=k,lanes=l,g= db,brightness=bright,seed=seed,calibration_columns=traincols,streams=streams,calls=calls,
                note='Calibration mean uses independent training columns. Price excludes numerical compiler or physical calibration shots. Cold-shot penalty shows first-matrix optical weight source only if every probe reloads independently.',
                results=out)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--widths',nargs='+',type=int,default=[48,64]);ap.add_argument('--seeds',nargs='+',type=int,default=[101,117,159,211]);v=ap.parse_args()
    cases=[('target','matched',0.,0,False),('mean','matched',0.,0,False),('mean','adaptive',0.,0,False),('target','matched',0.,4,False),
           ('mean','matched',.003,0,False),('mean','matched',.003,0,True),('mean','.72',.003,0,True)]
    for n in v.widths:
        for seed in v.seeds:
            print(json.dumps(panel(n,2,2,25 if n==48 else 24,100000,seed,cases),allow_nan=False),flush=True)
