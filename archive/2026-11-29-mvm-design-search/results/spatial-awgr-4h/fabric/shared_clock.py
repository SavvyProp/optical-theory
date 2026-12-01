"""Shared physical ring with all concurrently issued vectors on one time grid.

Each guide has one full-clock signal register and one full-clock idler register.
Launch/clear windows, different Fourier pump masks and neighboring, independent
vectors coexist on those same arrays. The clean field is compared against both
isolated-vector propagation and the ideal two independently programmed matrices.
"""
import argparse,datetime,json,math
from pathlib import Path
import numpy as np
from stationary_run import setup
from stationary_material import StationaryMaterial
from banked_star import NativeBanks,make_w
from bus_material import ModalCoupon
from wrappers import rotation
HERE=Path(__file__).resolve().parent

def rotate(data,phase):
    return np.fft.ifft(np.fft.fft(data,axis=-1)*phase,axis=-1)
class Shared:
    def __init__(self,op):
        self.op=op;c=op.c;self.T=1000/c['pitch'];self.clock=c['clock_ps'];self.Q=round(self.clock/self.T*op.FS)
        if abs(self.Q/op.FS*self.T-self.clock)>1e-7:raise ValueError('The selected circuit needs a finer common-clock grid.')
        self.freq=f=np.fft.fftfreq(self.Q)*op.FS;mid=(op.f-1)/2;self.sphase=np.exp(-2j*np.pi*(f[None,:]/op.walk_den+(f[None,:]-mid)*op.actual_s[:,None])-1j*op.return_curvature(f,True))
        self.iphase=np.exp(-2j*np.pi*(f[None,:]-mid)*op.actual_i[:,None]-1j*op.return_curvature(f,False));self.align=np.exp(2j*np.pi*(f[None,:]-mid)*op.out_align[:,None])
        mode=np.exp(1j*(.67*np.arange(op.sites)));self.z1=10**(-c['isolation_db']/20)*op.static_facet[:,None];self.z2=-self.z1*np.exp(1j*c['facet_offset']);self.aa=np.sqrt(1-abs(self.z1)**2)
        self.contra=None
        if op.contra:
            from duplex import CoupledDirections
            sav=op.freq;op.freq=self.freq;self.contra=CoupledDirections(op,op.device_seed);op.freq=sav
    def array(self,x,center):
        op=self.op;target=np.zeros((*x.shape[:-1],self.Q),complex);indices=(center+np.arange(op.ns)-op.c['pad']*op.FS)%self.Q
        # A padded observation can exceed one short ring circumference. The
        # returning packet tail adds coherently if it wraps into that clock.
        for j in range(0,len(indices),self.Q):
            target[...,indices[j:j+self.Q]]+=x[...,j:j+self.Q]
        return target
    def get(self,x,center):
        op=self.op;idx=(center+np.arange(op.ns)-op.c['pad']*op.FS)%self.Q;return x[...,idx]
    def pulse(self,center,start,end):
        op=self.op;c=op.c;n=op.sites;Q=self.Q
        # Evaluate periodic gate transfer using its interval midpoint as origin.
        midpoint=(start+end)/2
        t=((np.arange(Q)-center)/op.FS-midpoint+Q/op.FS/2)%(Q/op.FS)-Q/op.FS/2+midpoint
        if self.contra and c.get('physical_duplex_aperture'):
            g=op.contra.aperture(t[:,None],start,end,np.arange(n)).T
        else:
            e=c['edge_ps']*c['pitch']/1000;g=np.sin(rotation(t-start,e))*np.cos(rotation(t-end,e));g=np.broadcast_to(g,(n,Q))
        return g
    def propagate(self,s,i,p,return_high=False):
        op=self.op
        s,i=self.aa*s-self.z1.conj()*i,self.z1*s+self.aa*i
        s=np.ascontiguousarray(s);i=np.ascontiguousarray(i);p=np.ascontiguousarray(p)
        if self.contra:self.contra.plane(s,i,p,0);self.contra.mixed(s,i,p)
        f0=op.freq
        reset=None
        if getattr(op,'coupon',None) is not None and op.coupon.segments>1:
            from bus_material import walks
            d=op.coupon;tp,ti=walks(d);m=(op.f-1)/2;u=op.c['pitch']/1000;reset=(op.reset_i,op.reset_h)
            op.reset_i=np.exp(-2j*np.pi*(self.freq-m)*u*(ti/d.segments)*d.reset_fraction_error)
            op.reset_h=np.exp(1j*d.reset_phase_rad-2j*np.pi*(self.freq-2*m)*u*(tp/d.segments)*d.reset_fraction_error)
        op.freq=self.freq;op.one_mix(s,i,p);op.freq=f0
        if reset is not None:op.reset_i,op.reset_h=reset
        if self.contra:self.contra.mixed(s,i,p);self.contra.plane(s,i,p,1)
        s,i=self.aa*s-self.z2.conj()*i,self.z2*s+self.aa*i
        nxt=(rotate(s,self.sphase)*op.ds,rotate(i,self.iphase)*op.di)
        return (*nxt,p) if return_high else nxt
    def core(self,fields):
        op=self.op;c=op.c;step=c['issue_ps']/self.clock;J=c['nr_streams'];shoff=.25*self.Q/J;V=op.passes
        sched=[]
        for k in range(len(fields)):
            t=k*step+shoff/self.Q;b=math.floor(t);center=round((t-b)*self.Q)%self.Q;sched.append((b,center))
        last=max(v[0] for v in sched)+V
        X=[op.ingress(u) for u in fields];out=[None]*len(fields)
        s=np.zeros((1,op.sites,self.Q),complex);i=np.zeros_like(s);allocated=np.zeros(op.sites);tot=0.;worst_leak=0.
        floors=10**(-c['reset_db']/10)
        for now in range(last+1):
            pump=np.zeros_like(s)
            for k,(born,center) in enumerate(sched):
                t=now-born
                if t==V:
                    G=self.pulse(center,0.,1.+op.span_delay+1/op.walk_den);G=np.sqrt(floors+(1-floors)*G**2)
                    read=(np.sqrt(1-op.terminal_eps**2)*i+op.terminal_eps*op.terminal_phase[None,:,None]*s)*G
                    if np.any(op.out_align):read=rotate(read,self.align)
                    raw=np.einsum('hq,vhqt->vht',op.star_phase,op.bankview(read))*op.port/(op.norm*np.sqrt(op.m))
                    out[k]=self.get(raw,center)
                    bar=np.sqrt(np.maximum(floors,1-G**2));s*=bar;i*=bar
            for k,(born,center) in enumerate(sched):
                t=now-born
                if t==0:
                    G=self.pulse(center,-op.span_delay,1.);bar=np.sqrt(np.maximum(floors,1-G**2));s*=bar;i*=bar
                    s+=self.array(X[k],center)
                if 0<=t<V:pump+=self.array(op.pumps[t][None,:,:],center)
            if now<last:s,i=self.propagate(s,i,pump)
        return out
    def amp(self,raw):
        op=self.op;c=op.c;state=np.full((1,op.h),min(c['gain_db']+c['trim_db'],c['cap_db'])*np.log(10)/10)
        rg=np.random.default_rng(49127);ys=[]
        for x in raw:
            _,y,state,*_=op.amplifier(x,state,rg);ys.append(y)
        return ys
def run(art,which,seed,count,tag):
    rr=[json.loads(l) for l in (HERE/(art+'.jsonl')).open()];row=next(v for v in rr if 'result' in v and (which is None or v['geometry']['n']==which))
    r=row['result'];c=dict(r['config']);c.update(noise=False,source_vacuum=False,return_jitter_fs=0.,lap_phase=0.,facet_jitter=0.,contra_reflection_phase_jitter=0.)
    rg=np.random.default_rng(seed);n=r['n'];W=[make_w(rg,n,'dense') for _ in range(2)];x=rg.uniform(-np.sqrt(3),np.sqrt(3),(count,n));A=None;iso=None;ref=x;out=[]
    for j in range(2):
        op=StationaryMaterial(c,W[j],c['device_seed']+j,coupon=ModalCoupon(**row['coupon'])) if 'coupon' in row else NativeBanks(c,W[j],c['device_seed']+j)
        sh=Shared(op)
        if A is None:A=[op.encode(z[None]) for z in x];iso=list(A)
        A=sh.amp(sh.core(A));iso=sh.amp([op.flow(z,None,None,rg,True)[0] for z in iso]);ref=ref@W[j].T
        gold=np.concatenate([op.encode(z[None]) for z in ref]);g=np.concatenate(A);b=np.concatenate(iso)
        stats=lambda z:float(np.linalg.norm(z)/np.linalg.norm(gold))
        out.append(dict(shared_vs_isolated_RMS=stats(g-b),shared_vs_target_RMS=stats(g-gold),isolated_vs_target_RMS=stats(b-gold),
            per_vector_extra=[float(np.linalg.norm(aa-bb)/np.linalg.norm(cc)) for aa,bb,cc in zip(g,b,gold)],Q=sh.Q))
    return dict(source=art,n=n,seed=seed,vectors=count,physical_parallel_packets=c['nr_streams'],clock_ps=c['clock_ps'],issue_ps=c['issue_ps'],stages=out,tag=tag,
       scope='Simultaneous full-clock optical signal, idler, and supplied pump at every guide. Clean three-wave evolution and SOA memory. Direct pump on two independent matrices; independent sequence records separately exercise noisy pump reuse.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--sources',nargs='+',required=True);ap.add_argument('--name',default='concurrent-physical-audit');ap.add_argument('--vectors',type=int,default=10);ap.add_argument('--seed',type=int,default=932143);a=ap.parse_args();f=HERE/(a.name+'.jsonl');seen={x['source'] for l in f.open() for x in [json.loads(l)]} if f.exists() else set()
    for src in a.sources:
        if src in seen:continue
        try:v=run(src,None,a.seed,a.vectors,'finite shared ring')
        except (ValueError,ArithmeticError) as e:v=dict(source=src,rejected=str(e))
        with f.open('a') as ff:ff.write(json.dumps(v,separators=(',',':'))+'\n')
        print(src,v.get('stages',v.get('rejected')),flush=True)
