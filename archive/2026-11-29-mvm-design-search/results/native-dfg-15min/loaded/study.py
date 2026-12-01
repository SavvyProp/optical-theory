"""Finite-packet high-pump DFG on orthogonal native modes, signed real MVM."""
import argparse, ctypes, json, math, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'models'),str(ROOT/'results/multiplier-3h/semantic/sfg')]
from packed_lanes import tap_guard
from cascade_gain import calibration_gain
from interleaved_loops import clearance_calendar
from inverse_program import PHOTON_PJ, SOA
from nonlinear_compiler import iterate
from numpy.ctypeslib import ndpointer
LIB=ctypes.CDLL('/tmp/native-dfg-threewave.so')
ARR=ndpointer(dtype=np.complex128,flags='C_CONTIGUOUS')
LIB.propagate.argtypes=[ctypes.c_long,ARR,ARR,ARR,ctypes.c_int]
LIB.propagate.restype=None
N=64
HIGH_PHOTON_PJ=2*PHOTON_PJ
def timed(x,ns): return np.fft.ifft(x,n=ns)*ns
def energy(x): return float(np.sum(abs(x)**2))
def fieldgain(y,t):
    return 20*np.log10(np.maximum(1e-30,abs(np.sum(y*t.conj(),axis=-1)/np.sum(abs(t)**2,axis=-1))))
class Stage:
    def __init__(self,W,B,db,br,sl,period,up,loss,u,iters,steps,return_phase=0,output_db=0.,isolation_db=300.,bleed_phase=0.,compensate=True,return_jitter=0.,lap_extra_db=0.,facet_isolation_db=300.,facet_drift=0.,facet_offset=.7):
        self.B=B;self.H=N//B;self.up=up;self.ns=N*up;self.ext=(self.H-1)*up
        self.facet=10**(-facet_isolation_db/20) if facet_isolation_db<200 else 0.
        self.facet_drift=facet_drift;self.facet_offset=facet_offset
        self.output_trans=10**(-output_db/20);self.bleed=10**(-isolation_db/20);self.bleed_phase=bleed_phase;self.compensate=compensate;self.jitter=return_jitter
        self.steps=steps;self.gain=10**(db/10);self.br=br;self.slope=sl
        self.norm=math.sqrt(sl*HIGH_PHOTON_PJ*br)
        self.amp=10**(-.03/20)*math.sqrt(1-1e-4)
        self.cal=clearance_calendar(self.H,40*(1+(self.H-1)/N),12,period=period,db_cm=.03)
        ds=self.cal['extra_db_per_trip']
        self.ds=self.amp**2*10**(-(.4+ds+lap_extra_db)/20);self.di=self.amp**2*10**(-(.5+ds+lap_extra_db)/20)
        self.u=u;self.ret=10**(-loss/20)*np.exp(1j*return_phase)
        idx=np.arange(N);self.orders=idx.reshape(B,self.H)[:,::-1]
        self.reg=np.exp(2j*np.pi/N*self.orders[:,-1,None]*idx[None,:])
        self.qphase=np.exp(-2j*np.pi/N*idx[:,None]*np.arange(2*N-1)[None,:])
        self.idx=np.indices(W.shape);self.store={};self.mean={}
        factor=np.array([self.ds**t*self.di**(self.H-1-t) for t in range(self.H)])
        self.coeff=B/math.sqrt(self.gain)/self.amp**2/factor
        basis=np.eye(N)
        def operator(w):
            self.set_program(w)
            return self.flow(basis,None).T*math.sqrt(self.gain)
        program,hist,_=iterate(W.astype(complex),W,operator,iters,4)
        self.fit=min(hist);self.set_program(program)
    def set_program(self,w):
        r,j=self.idx;a=np.zeros((2*N-1,N),complex);a[r+j,j]=w
        h=np.fft.ifft(a,axis=1).T*self.qphase
        fields=timed(h[self.orders]*self.coeff[None,:,None],self.ns)
        self.fields=np.concatenate([fields,fields[:,:,:self.ext]],axis=-1)
    def flow(self,x,mode,rng=None):
        def signal_vac(shape):
            amp=self.norm*math.sqrt(self.ns/(2*self.br))
            return amp*(rng.normal(size=shape)+1j*rng.normal(size=shape))
        base=tap_guard(timed(x,self.ns)*self.norm/math.sqrt(self.B),self.H-1,self.up,1.5,0,.3)*self.amp
        result=np.zeros((len(x),N),complex);self.lastcost=0.;self.depletion=0.;self.cold=0.
        dE=0.;pE=0.;u=self.u;r=self.ret
        for b in range(self.B):
            s=base.copy();i=np.zeros_like(s)
            if rng is not None:s+=signal_vac(s.shape)
            def cross(s,i,angle):
                if not self.facet:return s,i
                v=self.facet*np.exp(1j*angle);th=math.sqrt(1-self.facet**2)
                return th*s-v.conjugate()*i,v*s+th*i
            drift=self.facet_drift if mode=='load' and rng is not None else 0.
            for t,nom in enumerate(self.fields[b]):
                s,i=cross(s,i,.53*b)
                loc=(b,t)
                if mode is None:
                    v=np.sinh(abs(nom))*np.divide(nom,abs(nom),out=np.zeros_like(nom),where=abs(nom)>0)
                    cs=np.cosh(abs(nom));s,i=s*cs+v*i.conj(),i*cs+v*s.conj()
                else:
                    if loc in self.store and mode=='load':
                        mean=self.mean[loc]
                        drive=(nom-u*r*mean)/math.sqrt(1-u*u)
                        phase=np.exp(1j*rng.normal(0,self.jitter,(len(s),1))) if self.jitter and rng is not None else 1.
                        p=u*r*phase*self.store[loc]+math.sqrt(1-u*u)*drive
                    else:
                        p=np.broadcast_to(nom,s.shape).copy()
                        drive=nom/math.sqrt(1-u*u)
                    self.cold+=energy(nom)/(1-u*u)
                    self.lastcost+=energy(drive)
                    start=energy(p)
                    p=np.ascontiguousarray(p);s=np.ascontiguousarray(s);i=np.ascontiguousarray(i)
                    mix_hook=getattr(self,"three_wave_mix",None)
                    if mix_hook is None:LIB.propagate(s.size,s,i,p,self.steps)
                    else:mix_hook(s,i,p)
                    end=energy(p);dE+=start-end;pE+=start
                    if mode=='train':self.mean[loc]=np.mean(p,axis=0)
                    if mode=='load':self.store[loc]=p
                s,i=cross(s,i,np.pi+.53*b+self.facet_offset+drift)
                if t+1<self.H:
                    s*=self.ds
                    if rng is not None:s+=math.sqrt(1-self.ds**2)*signal_vac(s.shape)
                    i[:,:-self.up]=i[:,self.up:]*self.di;i[:,-self.up:]=0.
            bleed=self.bleed if mode is not None or self.compensate else 0.
            phase=np.exp(1j*self.bleed_phase) if mode=='load' and rng is not None else 1.
            collected=(i[:,:self.ns]+bleed*phase*s[:,:self.ns])*self.output_trans
            hook=getattr(self,"branch_window",None)
            if hook is not None:collected=hook(b,collected,mode)
            iy=np.fft.fft(collected,axis=-1)[:,:N]/self.ns
            result+=iy*self.reg[b]/math.sqrt(self.B)*self.amp/self.norm
        self.lastcost*=1/(self.slope*self.ns*.25)
        self.cold*=1/(self.slope*self.ns*.25)
        self.depletion=dE/max(pE,1e-25)
        return result
def evaluate(B,db,br,sl=.032,seed=101,calls=8,streams=3,up=4,loss=.8,u=.72,iters=7,steps=2,margin=.10,period=None,spontaneous=1,output_db=0.,isolation_db=300.,bleed_phase=0.,compensate=1,return_jitter=0.,reset=0,lap_extra_db=0.,facet_isolation_db=300.,facet_drift=0.,facet_offset=.7):
    period=period or {2:2500,4:1200,8:1000,1:6000}[B]; rg=np.random.default_rng(np.random.SeedSequence([seed,N]))
    W=rg.normal(size=(2,N,N));W/=np.linalg.norm(W,axis=-1,keepdims=True)
    test=rg.uniform(-math.sqrt(3),math.sqrt(3),(calls,streams,N))
    tr=np.random.default_rng(seed+722);nr=np.random.default_rng(seed+459)
    vs=np.random.default_rng(seed+9811)
    stages=[];amps=[];ampbias=[]
    for w in W:
        s=Stage(w,B,db,br,sl,period,up,loss,u,iters,steps,output_db=output_db,isolation_db=isolation_db,bleed_phase=bleed_phase,compensate=bool(compensate),return_jitter=return_jitter,lap_extra_db=lap_extra_db,facet_isolation_db=facet_isolation_db,facet_drift=facet_drift,facet_offset=facet_offset)
        train=tr.uniform(-math.sqrt(3),math.sqrt(3),(10,N))
        s.flow(train,'train')
        val=tr.uniform(-math.sqrt(3),math.sqrt(3),(4,streams,N))
        preco=np.array([s.flow(v,'load') for v in val]);s.store.clear()
        bias,_,make=calibration_gain(N,s.gain,br,30.,30.,.35,3.01,preco,val@w.T,.03)
        amps.append(make(bias+margin));ampbias.append(float(bias+margin));stages.append(s)
    cost=np.zeros((calls,2,3));errors=[];targetnorm=[]; gains=[[],[]];depletion=[];nominal=[]
    for q,x in enumerate(test):
        t=x@W[0].T@W[1].T;z=x
        for b,(s,a) in enumerate(zip(stages,amps)):
            if reset and q%reset==0:s.store.clear()
            desired=z.conj()@W[b].T
            pre=s.flow(z,'load',vs if spontaneous else None)
            clean,z,wall,_,_=a.step(pre,nr)
            cost[q,b]=[s.lastcost,wall,s.cold];gains[b].extend(fieldgain(clean,desired).tolist());depletion.append(s.depletion)
        errors.append(energy(z-t));targetnorm.append(energy(t))
    scale=1000/N**2
    return dict(branches=B,issue_period_ps=period,gain_db=db,brightness=br,slope_per_pj=sl,seed=seed,calls=calls,streams=streams,up=up,
      return_loss_db=loss,retained_amplitude=u,steps=steps,signal_spontaneous_vacuum=spontaneous,output_db=output_db,isolation_db=isolation_db,bleed_phase=bleed_phase,return_jitter=return_jitter,compensate=compensate,reset=reset,lap_extra_db=lap_extra_db,facet_isolation_db=facet_isolation_db,facet_drift=facet_drift,facet_offset=facet_offset,fit=[s.fit for s in stages],bias_db=ampbias,
      weak_native_gain_min_db=[min(v) for v in gains],projected_gain_5pct_db=[np.quantile(v,.05) for v in gains],
      pair_rms=np.sqrt(sum(errors)/sum(targetnorm)),max_batch_rms=max(np.sqrt(np.array(errors)/targetnorm)),
      mean_depletion=float(np.mean(depletion)),wall_fj_mac=((cost[:,:,0]+cost[:,:,1]).mean(axis=0)*scale).tolist(),
      weight_fj_mac=(cost[:,:,0].mean(axis=0)*scale).tolist(),amp_fj_mac=(cost[:,:,1].mean(axis=0)*scale).tolist(),
      cold_weight_fj_mac=(cost[:,:,2].mean(axis=0)*scale).tolist(),refresh_weight_fj_mac=(cost[1:,:,0].mean(axis=0)*scale).tolist(),
      calendar={k:v for k,v in stages[0].cal.items() if k in ('roundtrip_ps','clearing_slots','pipeline_periods','net_slack_ps','extra_db_per_trip')})
def logrow(record,path):
    with open(HERE/path,'a') as handle: handle.write(json.dumps(record)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key,default in dict(B=2,db=24.,br=180000,sl=.032,seed=101,calls=8,streams=3,up=4,loss=.8,u=.72,iters=7,steps=2,margin=.10,spontaneous=1,output_db=0.,isolation_db=300.,bleed_phase=0.,compensate=1,return_jitter=0.,reset=0,lap_extra_db=0.,facet_isolation_db=300.,facet_drift=0.,facet_offset=.7).items():
        ap.add_argument('--'+key,type=type(default),default=default)
    ap.add_argument('--out',default='trials.jsonl');args=vars(ap.parse_args());path=args.pop('out')
    row=evaluate(**args);logrow(row,path);print(json.dumps(row),flush=True)
