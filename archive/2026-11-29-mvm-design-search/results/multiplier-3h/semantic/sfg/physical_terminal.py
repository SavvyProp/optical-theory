"""Carry both the true DFG pump and the depleted SFG weight through complete MVMs."""
import json
from math import sqrt
import numpy as np
from ordinary_diagonals import layout,flow
from serial_terminal import design
from calibrated_return import ControlledBank
from nonlinear_compiler import iterate
from inverse_program import COUPLING,PORT_PHOTONS,SOA,PHOTON_PJ,PUMP_PHOTON_FJ,sampled_noise,relative
from grouped_circular_stress import to_time,depleted
class Terminal:
    def __init__(self,n,u,m,sl,streams,up,project=True,delay_ps=0.,extra_db=0.,gate=1.,leak=0.,calendar=None,*,return_loss_db=.8,pump_histories=1):
        self.n=n;self.u=u;self.m=m;self.sl=sl;self.s=streams;self.ns=n*up;self.past={}
        if not isinstance(pump_histories, int) or pump_histories < 1:
            raise ValueError("pump_histories must be a positive integer")
        self.pump_histories = pump_histories
        self.extra=extra_db;self.th=gate;self.step=gate*gate;self.leak=leak;self.calendar=calendar;self.native_mem={};self.time=0
        self.inner=10**(-(.3+extra_db)/20);self.ret=10**(-return_loss_db/20);self.proj=project;self.tau=delay_ps
        self.charge=0.;self.cold=0.;self.emitted=0.;self.lost=0.;self.excess=[]
    def apply(self,raw,model='three'):
        l=len(self.u);acc=np.zeros((len(raw),self.ns),complex)
        # Pump return can span multiple input issue periods. Native leakage has
        # its own calendar and is shared by all packets traversing this guide.
        pump_slot = self.time % self.pump_histories
        ring=self.time%self.calendar['pipeline_periods'] if self.calendar else 0;self.time+=1
        if ring in self.native_mem:acc+=self.leak*self.native_mem[ring]
        for b in range(l):
            t0=-self.u[b]/(COUPLING*sqrt(self.sl));nom=t0*self.inner**(self.m-1);fb=self.ret*self.inner**(self.m-1)
            pump_key = b if self.pump_histories == 1 else (b, pump_slot)
            if pump_key not in self.past:
                p=np.full_like(acc,t0);src=t0*t0
            else:
                blend=(t0-fb*self.ret*nom)/sqrt(1-fb*fb);src=blend*blend
                back=self.past[pump_key]
                if self.tau:
                    f=np.fft.fftfreq(self.ns)*self.ns/40
                    back=np.fft.ifft(np.fft.fft(back,axis=-1)*np.exp(-2j*np.pi*f*self.tau),axis=-1)
                p=fb*self.ret*back+sqrt(1-fb*fb)*blend
            self.cold+=t0*t0*PUMP_PHOTON_FJ/1000;self.charge+=src*PUMP_PHOTON_FJ/1000
            cur=to_time(raw[:,b],self.ns)*10**(-(.08+self.extra)*b/20)*self.th*self.step**(b*self.m)
            for j in range(self.m):
                before=p.copy()
                if model=='three':
                    new,cc=depleted(acc,p,cur,self.sl,12)
                    pp,_=depleted(p,acc,cur,self.sl,12)
                else:
                    theta=-COUPLING*sqrt(self.sl)*p.real
                    new=np.cos(theta)*acc+np.sin(theta)*cur;cc=np.cos(theta)*cur-np.sin(theta)*acc;pp=p
                # The DFG Manley-Rowe balance holds per temporal sample.
                if model=='three':
                    change=np.mean(abs(pp)**2-abs(p)**2);add=np.mean(abs(new)**2-abs(acc)**2)
                    if abs(change-add)>2e-5*max(1.,np.mean(abs(cur)**2),np.mean(abs(new)**2)):raise AssertionError('DFG energy sign or composition')
                self.emitted+=np.mean(abs(pp)**2-abs(p)**2)*PUMP_PHOTON_FJ/1000
                mean=pp.mean(axis=-1,keepdims=True)
                self.lost+=np.mean(abs(pp-mean)**2)*PUMP_PHOTON_FJ/1000
                p=np.broadcast_to(mean,pp.shape).copy() if self.proj else pp
                acc,cur=new,cc
                if j+1<self.m:p*=self.inner;acc*=10**(-(.25+self.extra)/20)*self.step;cur*=10**(-(.25+self.extra)/20)*self.step
            self.past[pump_key]=p
            self.excess.append(np.mean(abs(p)**2)/(nom*nom)-1)
            if b+1<l:acc*=10**(-(.25+self.extra)/20)*self.step
        if self.calendar:
            slots=self.calendar['clearing_slots'];hops=slots+1
            self.native_mem[ring]=acc*self.leak**hops*self.th**slots*10**(-(.25+self.extra)*hops/20)
        return np.fft.fft(self.th*acc,axis=-1)[:,:self.n]/self.ns

def case(n,k,l,tm,db,br,seed,sl,profile,mode,proj,return_w,calls=17,streams=3,train=20):
    g0=10**(db/10);u,c=design(l,.65,tm,.25,.08,.25,.3,groups=l);alpha=c.sum()/sqrt(l);rw=c*sqrt(l)/alpha;g=g0*alpha**2;up=24
    rg=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rg.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='correlated':ws=.3*ws+.7*ws[:,:1,:];ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    xs=rg.uniform(-sqrt(3),sqrt(3),(calls,streams,n))
    if profile=='crest':xs[:,0]=1
    def fit(w):
        mk=lambda v:layout(v,k,l,g,sl);v,h,_=iterate(w.astype(complex),w,lambda a:flow(mk(a),np.eye(n),g,sl,rw,br,'rotation')[0].T,15,4)
        return mk(v)
    programs=list(map(fit,ws));idx=np.concatenate([np.arange(2*n-1)+3*a*n for a in range(l)])
    def bank(learn):
        b=ControlledBank(n,l,up,.8,'.72',.003,0.,0.,np.random.default_rng(seed),controller='mean',learn=learn,known_delay=True)
        b.indices=idx;return b
    banks=[bank(False) for _ in ws];calrng=np.random.default_rng(seed+689)
    if return_w:
        for j,w in enumerate(ws):
            cal=bank(True);cal.reset();flow(programs[j],calrng.uniform(-sqrt(3),sqrt(3),(train,n)),g,sl,rw,br,'depleted',device=cal)
            banks[j].mean=cal.mean
    terminals=[Terminal(n,u,tm,sl,streams,up,proj,.003) for _ in ws]
    err=ref=wp=wnd=0.;cold=0.;per=[];stats=[];gain=[]
    nr=np.random.default_rng(seed+117);sn=sqrt(PORT_PHOTONS/br)
    for m,x in enumerate(xs):
        z=x;target=x@ws[0].T@ws[1].T
        for j,w in enumerate(ws):
            b=banks[j] if return_w else None
            if b:b.reset()
            y,weight,_,raw=flow(programs[j],z,g,sl,rw,br,'depleted',device=b,collect_raw=True)
            rawsum=np.einsum('sln,l->sn',raw,c);np.testing.assert_allclose(y,rawsum*sqrt(g0/br),rtol=1e-12,atol=1e-12)
            old=z;z=terminals[j].apply(raw,mode)*sqrt(g0/br)
            if j==0:
                gain.extend((20*np.log10(np.abs(np.sum(z*(old@w.T).conj(),axis=1)/np.sum(abs(old@w.T)**2,axis=1)))).tolist())
                cold+=weight;wp+=b.total[1] if b else weight
                stats.append(relative(z,y))
            z+=sampled_noise(nr,z.shape,g0)*sn
        err+=np.sum(abs(z-target)**2);ref+=np.sum(abs(target)**2);per.append(relative(z,target))
    tr=terminals[0];sig=n*br*PHOTON_PJ*(1-1/g0)/SOA;fj=1000/(n*n);mult=1/.25/calls
    return dict(n=n,k=k,l=l,db=db,brightness=br,seed=seed,slope=sl,profile=profile,DFG_model=mode,DFG_monochrome_filter=proj,actual_SFG_return=return_w,
                same17_or_freshW_fj=(sig+(wp+tr.charge)*mult)*fj,independent_freshW_fixed_end_fj=(sig+(cold+tr.charge)*mult)*fj,
                same17_complete_DFG_charge_optical_pj=tr.charge,all_cold_terminal_sum_pj=tr.cold,pump_energy_delivered_by_DFG_optical_pj=tr.emitted,
                pulse_filter_residual_energy_sum_pj=tr.lost,peak_DFG_return_power_change_vs_nominal=max(abs(np.array(tr.excess))),
                terminal_field_error_vs_ideal_linear=max(stats),noisy_pair=sqrt(err/ref),per_column_group_pair=per,
                projected_stage1_gain_db_quantiles=np.quantile(gain,[0,.05,.5,.95,1]).tolist(),num_independent_streams=streams,calls=calls,
                terminal_visits=l*tm,compute_visits=sum(len(a) for a,_ in programs[0]),installed_guides_lower_rate=k+1,source_teeth=l*(2*n-1),span_thz=((3*l-1)*n-2)*.025)
if __name__=='__main__':
    for n,k,l in [(48,2,2),(64,4,1)]:
        for seed in [101,159,261126]:
            for profile in ['dense','crest','correlated']:
                for mode,pr,rw in [('linear',True,False),('three',True,False),('three',True,True),('three',False,True)]:
                    print(json.dumps(case(n,k,l,3,25,100000,seed,4.,profile,mode,pr,rw),allow_nan=False),flush=True)
