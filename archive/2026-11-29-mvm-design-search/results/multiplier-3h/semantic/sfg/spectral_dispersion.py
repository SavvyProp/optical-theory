"""Split-step propagation with group-delay mismatch and GDD for every SFG band."""
import argparse,json
from math import sqrt,pi
import numpy as np
from packed_lanes import work,solve,schedule
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,COUPLING,SOA,sampled_noise
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

class DispersiveMixer:
    def __init__(self,n,lanes,up,delays,gdds,steps,pad_ps=2.,deembed=True,reference='end',pump_center_thz=None,chirp=0.):
        self.n=n;self.lanes=lanes;self.up=up;self.delays=delays;self.gdds=gdds
        self.steps=steps;self.pad_ps=pad_ps;self.deembed=deembed;self.cache={};self.reference=reference;self.pump_center=pump_center_thz;self.chirp=chirp
    def phases(self,raw):
        if raw in self.cache:return self.cache[raw]
        dt=40/(self.n*self.up)
        pad=round(self.pad_ps/dt);ns=raw+2*pad
        f=np.fft.fftfreq(ns,d=dt)
        fd=(self.n-1)*.025/2;fp=((2*self.lanes-1)*self.n-1)*.025/2 if self.pump_center is None else self.pump_center
        phases=[]
        for tau,gdd,center in zip(self.delays,self.gdds,[fd,fp,fd+fp]):
            om=2*pi*(f-center)
            phases.append(tau*om+.5*gdd*om**2)
        a=np.array(phases)
        half=np.exp(-.5j*a/self.steps);full=np.exp(-1j*a/self.steps);comp=np.exp(1j*a) if self.deembed else np.ones_like(a)
        pre=np.exp(.5j*a) if self.deembed and self.reference=='mid' else np.ones_like(a)
        if self.deembed and self.reference=='mid':comp=np.exp(.5j*a)
        self.cache[raw]=(pad,half,full,comp,pre);return self.cache[raw]
    def __call__(self,d,p,c,slope,model):
        pad,half,full,comp,pre=self.phases(d.shape[-1]);m=self.steps
        k=COUPLING*sqrt(slope)/m
        def expand(z):return np.pad(z,[(0,0)]*(z.ndim-1)+[(pad,pad)])
        def lp(z,f):return np.fft.ifft(np.fft.fft(z,axis=-1)*f,axis=-1)
        d=lp(expand(d),half[0]*pre[0]);p=lp(expand(p),half[1]*pre[1]);c=lp(expand(c),half[2]*pre[2])
        def deriv(d,p,c,phase):return -phase.conj()*p.conj()*c,-phase.conj()*d.conj()*c,phase*d*p
        for j in range(m):
            phase=np.exp(1j*self.chirp*((j+.5)/m-.5)**2)
            if model=='depleted':
                x1,y1,z1=deriv(d,p,c,phase)
                x2,y2,z2=deriv(d+.5*k*x1,p+.5*k*y1,c+.5*k*z1,phase)
                x3,y3,z3=deriv(d+.5*k*x2,p+.5*k*y2,c+.5*k*z2,phase)
                x4,y4,z4=deriv(d+k*x3,p+k*y3,c+k*z3,phase)
                d=d+k/6*(x1+2*x2+2*x3+x4)
                p=p+k/6*(y1+2*y2+2*y3+y4)
                c=c+k/6*(z1+2*z2+2*z3+z4)
            elif model=='rotation':
                a=k*abs(p);b=phase*k*p*np.sinc(a/pi);d,c=d*np.cos(a)-b.conj()*c,d*b+c*np.cos(a)
            else:c+=k*phase*d*p
            if j+1==m:
                d=lp(d,half[0]*comp[0]);c=lp(c,half[2]*comp[2])
            else:
                d=lp(d,full[0]);p=lp(p,full[1]);c=lp(c,full[2])
        cut=slice(pad,-pad) if pad else slice(None)
        return d[...,cut],c[...,cut]

def experiment(n,k,l,seed,db,delay,gdd,calibrated,up=20,steps=8,cols=12,outer=6,guarded=True):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@ws[0].T;v=t@ws[1].T
    slope=4.;g=10**(db/10);eg=1.5 if guarded else .3;h=1. if guarded else None;loss=0 if guarded else .2;tap=.3 if guarded else 0.
    dev=DispersiveMixer(n,l,up,[0,delay*.4,delay],[0,0,gdd],steps)
    p,a=solve(ws[0],k,l,slope,g,loss,eg,up,outer,guard=h,taploss=tap,device=dev if calibrated else None)
    q,b=solve(ws[1],k,l,slope,g,loss,eg,up,outer,guard=h,taploss=tap,device=dev if calibrated else None)
    def run(p,x):return work(p,x,slope,g,up,loss,eg,'depleted',guard=h,taploss=tap,device=dev)
    y,opt,_=run(p,x);z=run(q,y)[0];nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]))
    zn=run(q,y+sampled_noise(nr,y.shape,g))[0]+sampled_noise(nr,y.shape,g)
    amp=n*PORT_PHOTONS*PHOTON_PJ*(1-1/g)/SOA;e=evaluate((MVMCall(i,n*n,amp,(PumpRead('W',0,opt,.99),)) for i in range(17)),{'W':ReturnPath(.8)})
    return dict(width=n,physical_guides=k,lanes=l,db=db,seed=seed,delta_delay_ps=[0,.4*delay,delay],total_gdd_ps2=[0,0,gdd],
                dispersion_calibrated=calibrated,perhop_linear_deembedding=True,up=up,split_steps=steps,outer_iterations=outer,columns=cols,
                training_basis_errors=[min(a),min(b)],single_deterministic=relative(y,t),pair_deterministic=relative(z,v),pair_noisy=relative(zn,v),
                single_expected=np.sqrt((np.sum(abs(y-t)**2)+(g-1)/PORT_PHOTONS*y.size)/np.sum(abs(t)**2)),
                fresh_fj=e['fresh_wall_fj_per_mac'],same17_fj=e['wall_fj_per_mac'],
                active_pump_teeth=n*l,pump_span_thz=((2*l-1)*n-1)*.025,idler_span_thz=(2*l*n-2)*.025)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--width',type=int,default=24);ap.add_argument('--branches',type=int,default=2)
    ap.add_argument('--lanes',type=int,default=3);ap.add_argument('--up',type=int,default=20)
    ap.add_argument('--outer',type=int,default=6);ap.add_argument('--split',type=int,default=8);ap.add_argument('--gains',nargs='+',type=float,default=[22,24])
    ap.add_argument('--delays',nargs='+',type=float,default=[0,.04,.1,.2,.5]);ap.add_argument('--gdd',nargs='+',type=float,default=[0.])
    ap.add_argument('--calibrate',nargs='+',type=int,default=[0,1]);a=ap.parse_args()
    for db in a.gains:
        for d in a.delays:
            for gd in a.gdd:
                for c in a.calibrate:
                    print(json.dumps(experiment(a.width,a.branches,a.lanes,261126,db,d,gd,bool(c),up=a.up,outer=a.outer,steps=a.split),allow_nan=False),flush=True)
