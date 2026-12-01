"""Synchronized 17-column pump return using actual depleted field and modal filtering."""
import argparse,json
from math import sqrt
import numpy as np
from wrapped_sfg import solve,through
from inverse_program import PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,relative,sampled_noise
from grouped_circular_stress import depleted

class ReturnBank:
    def __init__(self,n,policy,loss,refill_eff):
        self.n=n;self.policy=policy;self.trans=10**(-loss/10);self.refill_eff=refill_eff
        self.pulses={}
        self.stats=[]
    def read(self,slot,data,target,idler,slope,steps):
        ns=len(target);nom=np.sum(abs(target)**2)/ns
        if slot in self.pulses:
            prev=sqrt(self.trans)*self.pulses[slot]
            incoming=np.sum(abs(prev)**2,axis=1)/ns
            if self.policy=='scalar':
                pump=prev*np.sqrt(nom/incoming)[:,None];added=np.maximum(0,nom-incoming)
            elif self.policy=='project':
                # Ideal programmable projection onto this particular full
                # N-tooth target. It eliminates residual mode/phase mismatch.
                pr=np.sum(target.conj()*prev,axis=1)/(ns*nom)
                pump=np.broadcast_to(target,data.shape).copy();added=nom*(1-np.minimum(1,abs(pr)**2))
            elif self.policy=='coherent_tap':
                # A passive beamsplitter couples back a fresh phase-locked
                # copy. The coupling maximizes target steady state relative
                # to one nominal fresh copy driving the port.
                r=sqrt(self.trans)
                pump=r*prev+(1-r*r)*target
                added=np.full(len(data),(1-r*r)*nom)
            else:
                pump=prev;added=np.zeros(len(data))
        else:
            pump=np.broadcast_to(target,data.shape);added=np.full(len(data),nom)
        dat,gen=depleted(data,pump,idler,slope,steps)
        residual,gen2=depleted(pump,data,idler,slope,steps)
        np.testing.assert_allclose(gen,gen2,rtol=1e-9,atol=1e-8)
        f=np.fft.fft(residual,axis=1);f[:,self.n:]=0
        ret=np.fft.ifft(f,axis=1)
        pr=np.sum(target.conj()*ret,axis=1)/(ns*nom)
        self.stats.append([nom*len(data),sum(added),sum(abs(pr)**2*nom),
                           np.sum(abs(ret)**2)/ns,np.sum(abs(residual-pump)**2)/ns])
        self.pulses[slot]=ret
        return dat,gen
    def one(self):
        nom,added,match,filtered,dist=np.sum(self.stats,axis=0)
        self.stats=[]
        return dict(refill=added/nom,mode=match/nom,comb=filtered/nom,field_change=np.sqrt(dist/nom))

def example(n,k,db,seed,policy,loss=.8,calls=17,streams=6,edge=.3,up=12,profile='dense'):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    ds=rng.normal(size=(2,n,n));ds/=np.linalg.norm(ds,axis=2,keepdims=True)
    if profile=='correlated':
        ds=ds*.3+ds[:,:1,:]*.7;ds/=np.linalg.norm(ds,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(calls,streams,n))
    gain=10**(db/10);slope=4.
    budgets=[];ps=[];banks=[]
    for w in ds:
        p,_=solve(w,k,slope,gain,12,.85,.2,edge,up)
        ps.append(p)
        budgets.append(sum(np.sum(abs(v)**2) for v in p)*PUMP_PHOTON_FJ/1000)
        banks.append(ReturnBank(n,policy,loss,.25))
    totals=np.zeros(2);errs=[];single=[];matched=[];deviation=[];refills=[];nr=np.random.default_rng(seed+731)
    for call in x:
        target=call@ds[0].T;pair_target=target@ds[1].T
        y=through(ps[0],call,slope,gain,.2,edge,up,exact=True,interaction=banks[0].read)
        yn=y+sampled_noise(nr,y.shape,gain)
        zn=through(ps[1],yn,slope,gain,.2,edge,up,exact=True,interaction=banks[1].read)+sampled_noise(nr,y.shape,gain)
        for i,b in enumerate(banks):
            v=b.one();totals[i]+=v['refill']*budgets[i]
            if i==0:matched.append(v['mode']);deviation.append(v['field_change']);refills.append(v['refill'])
        single.append(np.sqrt((np.sum(abs(y-target)**2)+(gain-1)/PORT_PHOTONS*y.size)/np.sum(abs(target)**2)))
        errs.append(relative(zn,pair_target))
    amp=n*PORT_PHOTONS*PHOTON_PJ*(1-1/gain)/SOA
    return dict(width=n,branches=k,db=db,seed=seed,streams=streams,policy=policy,return_db=loss,edge_ps=edge,profile=profile,
                calls=calls,fresh_fj=(budgets[0]/.25+amp)*1000/n**2,same17_fj=(totals[0]/(calls*.25)+amp)*1000/n**2,
                other_W_same17_fj=(totals[1]/(calls*.25)+amp)*1000/n**2,mean_pair=np.mean(errs),max_pair=max(errs),
                calls_pair=errs,calls_single=single,calls_mode=matched,field_distortion=deviation,fill_or_restore=refills,
                note='Independent streams use separate banks. All columns processed end to end; second matrix phases, noise, and pump depletion are propagated.')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--widths',nargs='+',type=int,default=[48]);a.add_argument('--branches',nargs='+',type=int,default=[4])
    a.add_argument('--gains',nargs='+',type=float,default=[24]);a.add_argument('--seeds',nargs='+',type=int,default=[101,117,261126])
    a.add_argument('--policies',nargs='+',default=['scalar','coherent_tap','project','passive']);a.add_argument('--losses',nargs='+',type=float,default=[.8])
    z=a.parse_args()
    for n in z.widths:
        for k in z.branches:
            for g in z.gains:
                for s in z.seeds:
                    for l in z.losses:
                        for p in z.policies:
                            print(json.dumps(example(n,k,g,s,p,l),allow_nan=False),flush=True)
