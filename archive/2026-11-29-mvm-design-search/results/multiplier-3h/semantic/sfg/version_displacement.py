"""Recycle optical controls across changed W only to the extent their physical field overlaps."""
import argparse,json
from math import sqrt
import numpy as np
from ordinary_diagonals import flow,layout
from packed_reservoir import Bank
from serial_terminal import design
from nonlinear_compiler import iterate
from inverse_program import PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,relative,sampled_noise
from grouped_circular_stress import depleted
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def overlap_coupler(old,new,r):
    cold=np.vdot(new,new).real;past=r*r*np.vdot(old,old).real;cross=np.vdot(old,new)
    gain=r*abs(cross)
    if gain<1e-16:return 0.,1.
    u=2*gain/(cold+past+sqrt(max(0.,(cold+past)**2-4*gain**2)))
    return min(.99999,u),np.exp(1j*np.angle(cross))

class VersionBank(Bank):
    def __init__(self,*a,policy='displace'):
        super().__init__(*a);self.old={};self.policy=policy
    def __call__(self,d,target,idl,slope,mode):
        slot=self.slot;self.slot+=1;ns=self.ns;units=PUMP_PHOTON_FJ/(1000*ns)
        fresh=np.vdot(target,target).real
        if slot not in self.store or self.policy=='cold':
            pump=np.broadcast_to(target,d.shape);cost=fresh;overlap=0.;coupler=0.
        else:
            old=self.old[slot];coupler,phase=overlap_coupler(old,target,self.r)
            overlap=abs(np.vdot(old,target))**2/(np.vdot(old,old).real*fresh)
            incoming=(target-coupler*self.r*phase*old)/sqrt(1-coupler**2)
            cost=np.vdot(incoming,incoming).real
            pump=coupler*self.r*phase*self.store[slot]+sqrt(1-coupler**2)*incoming
        a,c=depleted(d,pump,idl,slope,12)
        pp,_=depleted(np.broadcast_to(pump,d.shape),d,idl,slope,12);self.store[slot]=self.project(pp)
        self.old[slot]=target.copy()
        self.total+=np.array([fresh,cost,fresh*overlap,fresh*coupler,
                    np.sum(abs(pump-target)**2)/len(d),0.,0.])*units
        return a,c
def sequence(n,calls,rng,kind,step):
    def normalized(a):return a/np.linalg.norm(a,axis=1,keepdims=True)
    w=normalized(rng.normal(size=(n,n)));arr=[]
    for j in range(calls):
        if j:
            if kind=='independent':w=normalized(rng.normal(size=(n,n)))
            elif kind=='rank1':
                dl=np.outer(rng.normal(size=n),rng.normal(size=n))
                w=normalized(w+step*np.linalg.norm(w)/np.linalg.norm(dl)*dl)
            elif kind=='sign':w=-w
            elif kind=='permute':w=w[rng.permutation(n)]
        arr.append(w.copy())
    return arr
def experiment(n,k,l,gdb,bright,seed,kind,step,calls=17,streams=3):
    g0=10**(gdb/10);u,co=design(l,.65,3,.25,.08,.25,.3,groups=l);alpha=co.sum()/sqrt(l);g=g0*alpha**2;rw=co*sqrt(l)/alpha
    fixed=np.sum(u*u)/.032;slope=4.;up=max(24,6*l+4);rng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    matrices=[sequence(n,calls,rng,kind,step) for _ in [0,1]];inputs=rng.uniform(-sqrt(3),sqrt(3),(calls,streams,n))
    masks=[]
    for ws in matrices:
        found={}
        for w in ws:
            key=w.tobytes()
            if key not in found:
                mk=lambda v:layout(v,k,l,g,slope)
                c,_,_=iterate(w.astype(complex),w,lambda z:flow(mk(z),np.eye(n),g,slope,rw,bright,'rotation')[0].T,12,4)
                found[key]=mk(c)
        masks.append([found[w.tobytes()] for w in ws])
    out=[]
    for policy in ['cold','displace']:
        banks=[VersionBank(n,l,up,.8,'matched',0.,0.,0.,np.random.default_rng(seed+s),policy=policy) for s in [0,1]]
        for bb in banks:bb.indices=np.concatenate([np.arange(2*n-1)+3*j*n for j in range(l)])
        nr=np.random.default_rng(seed+1773);cost=fresh=over=uc=target_norm=actual_error=0.;dist=[];call_rmse=[]
        for j,x in enumerate(inputs):
            z=x
            for d in [0,1]:
                bank=banks[d];bank.reset();z,_,_=flow(masks[d][j],z,g,slope,rw,bright,'depleted',up=up,device=bank)
                z+=sampled_noise(nr,z.shape,g0)*sqrt(PORT_PHOTONS/bright)
                if d==0:
                    nom,wt,ov,uavg,dev,*_=bank.total;cost+=wt;fresh+=nom;over+=ov;uc+=uavg;dist.append(sqrt(dev/nom))
            target=x@matrices[0][j].T@matrices[1][j].T;target_norm+=np.sum(abs(target)**2);actual_error+=np.sum(abs(z-target)**2)
            call_rmse.append(relative(z,target))
        signal=n*bright*PHOTON_PJ*(1-1/g0)/SOA
        base=evaluate((MVMCall(j,n*n,signal,(PumpRead('end',0,fixed,1.),)) for j in range(calls)),{'end':ReturnPath(1.4)})
        out.append(dict(policy=policy,estimated_weight_source_fraction_of_fresh=cost/fresh,weighted_modal_overlap=over/fresh,
                        mean_optical_coupler_amplitude=uc/fresh,actual_17_energy_fj=base['wall_fj_per_mac']+cost/.25/calls*1000/n**2,
                        weighted_noisy_pair_error=sqrt(actual_error/target_norm),mean_frobenius_weight_change=np.mean([relative(matrices[0][j],matrices[0][j-1]) for j in range(1,calls)]),
                        per_call_input_pump_error=dist,per_call_pair_error=call_rmse))
    return dict(width=n,k=k,lanes=l,gain_db=gdb,brightness=bright,seed=seed,sequence=kind,rank_one_relative_step=step,calls=calls,streams=streams,
                pump_return_db=.8,actual_depleted_field_return=True,control_assumption='Programmable complex displacement based on nominal old and new masks; residual discrepancy remains in the returned field.',results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=48);p.add_argument('--seeds',nargs='+',type=int,default=[101,117]);z=p.parse_args()
    for seed in z.seeds:
        for kind,step in [('same',0.),('independent',0.),('sign',0.),('rank1',.05),('rank1',.25),('rank1',.8),('permute',0.)]:
            print(json.dumps(experiment(z.width,2,2,25,100000,seed,kind,step),allow_nan=False),flush=True)
