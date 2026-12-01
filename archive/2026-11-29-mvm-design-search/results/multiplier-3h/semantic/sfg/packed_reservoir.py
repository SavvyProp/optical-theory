"""Phase-dispersive weight return and coupler over-injection for a complete W X."""
import argparse,json
from math import sqrt,pi
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.fft import next_fast_len
from packed_lanes import work,solve
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,sampled_noise
from grouped_circular_stress import depleted
from serial_terminal import design
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

class Bank:
    def __init__(self,n,l,up,loss,coupler,tau,gdd,phase,rng,random_walk=False):
        self.n=n;self.l=l;self.up=up;self.ns=n*up;self.r=10**(-loss/20)
        self.u=self.r if coupler=='matched' else float(coupler)
        self.inj_amp=(1-self.u*self.r)/sqrt(1-self.u*self.u)
        self.tau=tau;self.gdd=gdd;self.ph=phase;self.rng=rng;self.random_walk=random_walk
        self.store={};self.cache={};self.indices=np.concatenate([np.arange(n)+2*j*n for j in range(l)])
        self.frac=np.zeros(3)
    def reset(self):
        self.slot=0;self.total=np.zeros(7)
        self.frac=(self.frac+self.rng.normal(size=3)) if self.random_walk else np.ones(3)
    def project(self,x):
        count=x.shape[-1];ns=self.ns
        if count not in self.cache:
            t=np.arange(count-ns);tail=np.exp(2j*pi*t[:,None]*self.indices[None,:]/ns)
            gram=np.eye(len(self.indices))*ns+tail.conj().T@tail
            self.cache[count]=cho_factor(gram),tail
        g,tail=self.cache[count];s=x[:,:ns].copy()
        if count>ns:s[:,:count-ns]+=x[:,ns:]
        rhs=np.fft.fft(s,axis=1)[:,self.indices]
        amps=cho_solve(g,rhs.T).T
        full=np.zeros((len(x),ns),complex);full[:,self.indices]=amps
        base=np.fft.ifft(full,axis=1)*ns
        return np.concatenate((base,base[:,:count-ns]),axis=1)
    def phase_path(self,x):
        pad=max(10,round(self.ns*.1));nr=next_fast_len(x.shape[1]+2*pad);dt=40/self.ns
        t=np.zeros((len(x),nr),complex);t[:,pad:pad+x.shape[1]]=x
        freq=np.fft.fftfreq(nr,d=dt);center=(self.indices[-1]+self.indices[0])*.025/2
        om=2*pi*(freq-center);v=self.frac
        shape=self.ph*v[0]+self.tau*v[1]*om+.5*self.gdd*v[2]*om*om
        t=np.fft.ifft(np.fft.fft(t,axis=1)*np.exp(1j*shape),axis=1)
        return t[:,pad:pad+x.shape[1]]
    def __call__(self,d,target,idl,slope,mode):
        slot=self.slot;self.slot+=1;N=self.ns;units=PUMP_PHOTON_FJ/(1000*N)
        nom=np.sum(abs(target)**2);cold=slot not in self.store
        if cold:
            p=np.broadcast_to(target,d.shape);injected=nom*len(d)
        else:
            p=self.u*self.r*self.phase_path(self.store[slot])+sqrt(1-self.u*self.u)*self.inj_amp*target
            injected=nom*len(d)*self.inj_amp**2
        dat,c=depleted(d,p,idl,slope,12);po,_=depleted(p,d,idl,slope,12)
        ret=self.project(po);self.store[slot]=ret
        proj=np.sum(target.conj()*ret,axis=1)/nom;incoming=np.sum(target.conj()*p,axis=1)/nom
        self.total+=np.array([len(d)*nom,injected,len(d)*nom if cold else 0.,
            nom*np.sum(abs(proj)**2),np.sum(abs(p-target)**2),np.sum(abs(ret)**2),
            nom*np.sum(abs(incoming-1)**2)])*units/len(d)
        return dat,c
def test(n,k,l,db,bright,seed,roundloss,coupler,tau,gdd,phi,random_walk=False,serial=True,calls=17,streams=4):
    g=10**(db/10);up=max(16,4*l)
    pu,co=design(l,.65,3,.25,.08,.25,.3)
    if serial:
        alpha=np.sum(co)/sqrt(2*l);rw=co*sqrt(2*l)/alpha;geff=g*alpha**2;fixed=sum(pu*pu)/.032
    else:rw=None;geff=g;fixed=0.
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(calls,streams,n));nr=np.random.default_rng(seed+733)
    p=[solve(w,k,l,4.,geff,0.,1.5,up,11,guard=1.,taploss=.3,terminal_weights=rw)[0] for w in ws]
    banks=[Bank(n,l,up,roundloss,coupler,tau,gdd,phi,np.random.default_rng(seed+i+13),random_walk) for i in [0,1]]
    cost=0.;fresh=0.;per=[];amps=[];ret=[];weighted=0.;ref=0.
    for col in x:
        y=col;targets=col@ws[0].T@ws[1].T
        for j in [0,1]:
            banks[j].reset()
            y,_,_=work(p[j],y,4.,geff,up,0.,1.5,'depleted',guard=1.,taploss=.3,
                       terminal_weights=rw,port_photons=bright,device=banks[j])
            y+=sampled_noise(nr,y.shape,g)*sqrt(PORT_PHOTONS/bright)
            if j==0:
                nom,added,cold,mode,dist,retained,incoming=banks[j].total
                cost+=added;fresh=nom;amps.append(sqrt(dist/nom));ret.append(mode/nom)
        per.append(relative(y,targets));weighted+=np.sum(abs(y-targets)**2);ref+=np.sum(abs(targets)**2)
    signal=n*bright*PHOTON_PJ*(1-1/g)/SOA
    quote=evaluate((MVMCall(i,n*n,signal,(PumpRead('term',0,fixed,1.),)) for i in range(17)),{'term':ReturnPath(1.4)})
    return dict(width=n,branches=k,lanes=l,db=db,port_photons=bright,seed=seed,return_db=roundloss,field_coupler=coupler,
                static_common_phase_rad=phi,group_delay_error_ps=tau,gdd_error_ps2=gdd,
                independent_random_walk=random_walk,finite_guard_least_squares_projection=True,
                main_weight_fresh_optical_pj=fresh,main_weight_mean_emitted_refill_pj=cost/calls,
                fresh_W_shared_terminal_fj=quote['wall_fj_per_mac']+fresh/.25*1000/n**2,
                same17_fj=quote['wall_fj_per_mac']+(cost/calls)/.25*1000/n**2,
                terminal_is_priced=serial,call_noisy_pair=per,energy_weighted_pair=sqrt(weighted/ref),
                call_template_field_errors=amps,call_return_mode_fractions=ret,active_teeth=l*n,
                occupied_pump_thz=((2*l-1)*n-1)*.025,signal_restoration_wall_pj=signal,rows=streams*calls)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--width',type=int,default=48);ap.add_argument('--lanes',type=int,default=2)
    ap.add_argument('--gdb',type=float,default=25);ap.add_argument('--bright',type=float,default=100000);ap.add_argument('--loss',type=float,nargs='+',default=[.2,.8])
    ap.add_argument('--couplers',nargs='+',default=['matched','.65']);ap.add_argument('--taus',nargs='+',type=float,default=[0,.005,.02])
    ap.add_argument('--gdd',nargs='+',type=float,default=[0,.001]);ap.add_argument('--phase',type=float,default=0.);a=ap.parse_args()
    for ls in a.loss:
        for c in a.couplers:
            for t in a.taus:
                for d in a.gdd:
                    print(json.dumps(test(a.width,2,a.lanes,a.gdb,a.bright,261126,ls,c,t,d,a.phase),allow_nan=False),flush=True)
