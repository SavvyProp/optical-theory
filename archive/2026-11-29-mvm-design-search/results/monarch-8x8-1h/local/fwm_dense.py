"""Depleted eight-visit BS-FWM, ideal cyclic ports with paid splitting and gain.

All native and pump modes propagate between visits. Return shapes on both
pumps are trained on separate data. The static amplifier restores selected
native bins and adds spontaneous noise; arbitrary inter-tooth pulse shapes,
finite gain recovery, terminal filter rolloff and compatible mode adapters
remain outside this periodic bound. Signed native data is not projected real.
"""
import json
import numpy as np
from kerr_echo import echo,rate,PHOTON,SOA,SOURCE,HERE,geometry,rows

def wave(coef,idx,n):
    spec=np.zeros((*coef.shape[:-1],n),complex);spec[...,idx%n]=coef
    return np.fft.ifft(spec,axis=-1)*n

class Dense:
    def __init__(self,epi,mismatch,db,sections,rng,kind='dense',ns=232,steps=18,bright=180000,gd=29.,wrapper=None,scale=1.,native_code=None):
        self.rng=rng;self.gamma=np.pi/epi;self.ns=ns;self.mix=echo(sections,mismatch,db);self.steps=steps
        self.w=rows(kind,rng);self.G=10**(gd/10);self.br=bright;self.photon=np.sqrt(PHOTON*bright)
        self.slot=10**(-1.4/40)/np.sqrt(2);self.hop=10**(-.15/20)
        self.visit=10**(-db*(sections-1)/20)
        f,s,i=geometry('crt');self.f=f-35;self.col=[np.where(s==j)[0] for j in range(8)]
        self.row=[np.where(i==j)[0] for j in range(8)]
        self.wrapper=wrapper;effective=self.w.astype(complex)*scale
        if native_code is not None:effective*=native_code[:,None]*native_code[None,:].conj()
        if wrapper is not None:
            # Fit each independently supplied difference tooth through the
            # static foreground port cross-talk, using the physical guide
            # labels associated with each native matrix entry.
            for diff in np.unique(f[:,None]-f[None,:]):
                rr,cc=np.where(f[:,None]-f[None,:]==diff)
                A=wrapper.imix[s[cc][None,:],s[cc][:,None]]*wrapper.omix[i[rr][None,:],i[rr][:,None]]
                effective[rr,cc]=np.linalg.solve(A,effective[rr,cc])
            self.shift=np.exp(-2j*np.pi*35*np.arange(ns)/ns)
        self.masks=[];self.u,_=rate(96,1.08);self.rho=10**(-1.08/20)
        for t in range(8):
            pp=[];rr=[]
            for site in range(8):
                out=(site-t)%8;ri=self.row[out];ci=self.col[site]
                q=self.f[ri,None]-self.f[None,ci]
                c=effective[np.ix_(ri,ci)]/(np.sqrt(self.G)*self.slot**2*self.hop**7*self.visit**8*self.gamma)
                er=np.linalg.norm(c)
                # A zero block requires neither working pump.
                lo=c/np.sqrt(er) if er>0 else c
                pp.append(wave(lo.ravel(),q.ravel(),ns));rr.append(np.sqrt(er)*np.ones(ns))
            self.masks.append(np.stack([pp,rr]))
    def flow(self,x,store=None,mean=None,training=False):
        w=self.wrapper
        if w is None:
            s=np.stack([wave(x[:,ci],self.f[ci],self.ns) for ci in self.col],axis=1)*self.slot*self.photon
        else:
            s=w.wi.input(x[:,w.sl],w.imix)*self.shift*self.slot*np.sqrt(2)*self.photon
        i=np.zeros_like(s);back=[];pay=0.;leaks=[]
        for t,mask in enumerate(self.masks):
            base=mask if store is None else mask-self.u*self.rho*mean[t]
            money=np.sum(abs(base)**2)/(self.ns*SOURCE*(1-self.u**2));pay+=money
            if store is None: pp=np.broadcast_to(mask[:,None,:,:],(2,len(s),8,self.ns)).copy()
            else:pp=base[:,None,:,:]+self.u*self.rho*store[t]
            locs=(np.arange(8)-t)%8
            s,ii,p,r=self.mix(s,i[:,locs],pp[0],pp[1],self.gamma,self.steps,1.)
            i[:,locs]=ii*self.visit;s*=self.visit
            h=np.stack((p,r));back.append(h.mean(axis=1) if training else h)
            if t<7:
                s*=self.hop;i*=self.hop
                if w is not None and not training:
                    for reg in (s,i):reg*=np.exp(1j*self.rng.normal(0,.006,size=(len(s),8,1)))
        if w is not None:
            lv=np.zeros((len(x),9,self.ns),complex);lv[:,:8]=i*self.shift.conj()
            out=np.zeros_like(x,dtype=complex)
            out[:,w.sl]=w.wo.output(lv,w.omix)*self.slot*np.sqrt(2)/self.photon
            return out,np.stack(back),float(pay)
        spec=np.fft.fft(i,axis=-1)/self.ns;out=np.zeros((len(x),64),complex)
        for site,ri in enumerate(self.row):
            idx=self.f[ri]%self.ns
            out[:,ri]=spec[:,site,idx]
        out*=self.slot*np.sqrt(self.G)/self.photon
        return out,np.stack(back),float(pay)
    def noise(self,v):
        return np.sqrt((self.G-1)/(2*self.br))*(self.rng.normal(size=v.shape)+1j*self.rng.normal(size=v.shape))

def run(epi,mis,loss,sec,kind,seed):
    rng=np.random.default_rng(seed);stage=[Dense(epi,mis,loss,sec,rng,kind),Dense(epi,mis,loss,sec,rng,'dense')]
    tracks=[None,None];means=[];cash=[[],[]];error=np.zeros(2);den=np.zeros(2);gains=[[],[]]
    for m in stage:
        _,mu,_=m.flow(rng.uniform(-np.sqrt(3),np.sqrt(3),(3,64)),training=True);means.append(mu)
    for j in range(6):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(2,64));target=x
        for k,m in enumerate(stage):
            o,tracks[k],p=m.flow(x,tracks[k],means[k]);target=target@m.w.T
            amp=np.mean(np.sum(abs(o)**2,axis=1))*m.br*PHOTON*(1-1/m.G)/SOA
            ase=64*(m.G-1)*PHOTON/SOA
            cash[k].append([p,amp+ase]);x=o+m.noise(o)
            error[k]+=np.sum(abs(x-target)**2);den[k]+=np.sum(abs(target)**2)
            proj=np.sum(x*target.conj(),axis=1)/np.sum(abs(target)**2,axis=1)
            gains[k].extend(20*np.log10(abs(proj)))
    prices=[]
    for rr in cash:
        a=np.asarray(rr);pump=(a[0,0]+95*np.mean(a[1:,0]))/96
        prices.append(dict(pump_fj_mac=pump*1000/4096,restore_fj_mac=np.mean(a[:,1])*1000/4096,
            total_fj_mac=(pump+np.mean(a[:,1]))*1000/4096))
    return dict(epi2_pj=epi,kerr_mismatch=mis,loss_db_per_junction=loss,sections=sec,kind=kind,seed=seed,
        rows=64,columns=64,independent_vectors=12,modal_rms_through_each_stage=np.sqrt(error/den).tolist(),
        min_projection_db=[min(g) for g in gains],per_stage_rails=prices)
if __name__=='__main__':
    with (HERE/'fwm-dense.jsonl').open('w') as out:
        for seed,kind in [(8851,'dense'),(81235,'aligned'),(7073,'identity'),(48261,'dense')]:
            for epi,mis,loss,sec in [(1,.05,.1,3),(3,.05,.1,3),(8.1923,.05,.1,3),(1,0.,0.,1)]:
                with np.errstate(over='raise',invalid='raise'):
                    try:r=run(epi,mis,loss,sec,kind,seed)
                    except FloatingPointError:
                        r=dict(status='numerically unresolved',epi2_pj=epi,kind=kind,seed=seed,sections=sec,
                               reason='Uncompensated high-crest propagation overflowed at this resolution.')
                out.write(json.dumps(r,allow_nan=False)+'\n');out.flush()
