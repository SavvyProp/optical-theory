"""Arbitrary twice-real-width MVM on a folded Fourier–Hankel bank with one slow link.

Each input rail has K complex coordinates. A fixed-tone DFG head generates a
separate spectral mirror while retaining the original. One programmable DFG
station per output rail receives both bands simultaneously, with two disjoint
weight subbands. K fixed relative delays per source group Fourier-resolve the
Hankel collisions. Only physically far-separated image cross-bands need broad
terminal filtering in the ideal compiler; loaded fields include every idler.
"""
import numpy as np
from scipy.linalg import hadamard
from tile_packet import Tile
from fitted_slip import FittedSlip
from slipping_ring import SlippingRing
from conjugate_linear import DoubleDFG
from iq_pair import decompose,iq
from local_area import local


class TwinSlip(FittedSlip):
    return_both=True
    configure_image=DoubleDFG.configure_image
    filt=staticmethod(DoubleDFG.filt)
    image=DoubleDFG.image

    def __init__(self,c,W,device):
        A,B=decompose(W);self.kappa=c['image_conversion'];self.mono=np.arcsinh(self.kappa);self.bridge=10**(-c.get('image_selector_db',.4)/20);self.gap=c['image_gap_bins']
        if 'coupon' in c:
            from material_tile import ModalCoupon,strength,cold
            self.die=ModalCoupon(**c['coupon']);self.tap=c.get('material_tap',1.);self.st=self.tap**.5;self.sb=(1-self.tap)**.5
            self.mux_half=10**(-self.die.native_mux_db/40);self.bypass=10**(-c.get('bypass_db',.025)/20)
            self.passive_unpumped=self.tap*10**(-cold(self.die)[0]/20)+(1-self.tap)*self.bypass
            c={**c,'slope':strength(self.die,25.),'pump_center_bins':(-self.gap+c['k']-1)/2}
        super().__init__({**c,'cg_steps':0,'loaded_epochs':0},B,device);self.configure_image(c);F=self.fs;m=self.m;k=self.k;n=self.n
        if hasattr(self,'die'):
            from material_tile import MaterialTile
            from material_taper import MaterialTaper
            MaterialTile.prepare_propagation(self);self.pairs=MaterialTaper.quadrature(self)
        self.mirror=np.exp(-2j*np.pi*self.gap*np.arange(F)/F);extra=c.get('cg_extra_bins',3);self.u=np.r_[np.arange(-self.gap-k+1-extra,-self.gap+k+extra),np.arange(-extra,2*k-1+extra)]
        if self.gap<=k-1+2*extra or (self.u.max()-self.u.min())*c['pitch']>6500 or len(self.u)>c.get('pump_cap',516):raise ValueError('Overlapping or overwide pump bands')
        if F/2<self.gap+3*k:raise ValueError('Numerical grid cannot hold every first-order image product')
        self.seed(A,B);self.c['cg_steps']=c.get('cg_steps',7);rng=np.random.default_rng(device+571309);small=1e-4
        src,_,_=self.physical_source(self.encode(iq(np.eye(2*n)))*small,rng,True);self.basisin=self.extended(src)/(small*self.norm);self.training=[]
        self.fit_real(W)
        for _ in range(c.get('joint_epochs',0)):
            if 2*n&(2*n-1):x=np.linalg.qr(rng.normal(size=(2*n,2*n)))[0]*np.sqrt(2*n)
            else:x=hadamard(2*n)*rng.choice([-1,1],2*n);x=x[:,rng.permutation(2*n)]
            sent=self.encode(iq(x));target=self.encode(iq(x@W.T));actual=np.empty_like(target)
            for b in range(0,2*n,8):
                now=sent[b:b+8];raw,_,_=self.flow(now,None,None,rng,True);st=np.full((len(now),m),min(30.,c['gain']+c['trim'])*np.log(10)/10)
                actual[b:b+len(now)]=self.amplifier(raw,st,rng)[1]
            e=target-actual;self.training.append(float(np.linalg.norm(e)/np.linalg.norm(target)));self.fit_real(W,c.get('loaded_step',.65)*np.einsum('ba,bqt->aqt',x,e)/(2*n))
        self.c['trim']+=c.get('deployment_trim_db',0.);self.ret=None;self.mean=self.flow(self.encode(np.zeros((1,n))),None,None,rng,True)[1]
        self.state=np.full((1,m),min(30.,self.c['gain']+self.c['trim'])*np.log(10)/10)
        sp=np.fft.fft(np.array(self.pumps),axis=-1)/F;active=abs(sp)>max(1e-12,abs(sp).max()*1e-9);addresses=np.rint(self.axis).astype(int)[active.any(axis=(0,1))]
        self.source_support=dict(max_per_mask=int(active.sum(axis=2).max()),unique_global=len(addresses),span_bins=int(max(addresses)-min(addresses)),written_complex_addresses=int(active.sum()),weighted_peak=float(abs(np.array(self.pumps)).max()))

    def seed(self,A,B):
        m,k,F=self.m,self.k,self.fs;j=np.arange(k);z=np.zeros((self.slot,m,F),complex);c=self.c
        norm=self.txlevel*self.port**2*np.sqrt(self.gain)*self.guidepass**(self.slot-1)
        for data,wi,amp,is_orig in [(j,B,np.cosh(self.mono)*self.pre_tau,True),(-self.gap-j,A,self.kappa*self.bridge*self.pre_tau,False)]:
            fourier=np.exp(2j*np.pi*data[:,None]*j[None,:]/k)
            for q in range(m):
                for p in range(m):
                    ts=(q-p)%m+m*j;offset=int(p>q)
                    for u in np.unique((data[:,None]+j).ravel()):
                        r=u-data;ok=(r>=0)&(r<k);ix=j[ok];rr=r[ok];target=np.zeros(k,complex)
                        ph=self.native_phase[q,rr]*(self.native_phase[p,ix] if is_orig else self.native_phase[p,ix].conj())
                        target[ok]=wi[q*k+rr,p*k+ix]*ph/(norm*amp*self.fband[rr]*self.post[rr]);target*=np.exp(-2j*np.pi*data*offset/k)
                        z[ts,q,u%F]=fourier.conj().T@target/k
        self.pumps=list(np.fft.ifft(z,axis=-1)*F)

    def image_ingress(self,raw):return raw*self.norm*self.port

    def physical_source(self,raw,rng,training):
        s,i,p=self.image(raw,rng,training);return (s+i*self.mirror)/(self.norm*self.port),s,p

    def linear_slip_inputs(self,q,path):
        F=self.fs;level=self.port*np.sqrt(self.gain)*self.guidepass**(self.slot-1)*path
        return np.array([self.basisin[:,(q-t)%self.m,F-self.slips[t,q]:2*F-self.slips[t,q]].conj()*level for t in range(self.slot)])

    @staticmethod
    def shift(x,phase):
        return np.fft.ifft(np.fft.fft(x,axis=-1)*phase,axis=-1)

    def facet(self,s,i,phase):
        from material_tile import MaterialTile
        return MaterialTile.facet(self,s,i,phase)

    def put(self,x):
        fs=self.fs;z=np.zeros((*x.shape[:-1],3*fs),complex);z[...,fs:2*fs]=x;return z

    def evolve(self,s,i,p):
        if hasattr(self,'die'):
            from material_tile import MaterialTile
            return MaterialTile.evolve(self,s,i,p)
        return super().evolve(s,i,p)

    def fit_real(self,w,delta=None):
        F=self.fs;m=self.m;u=self.u;goal=self.encode(iq(w.T));c=self.c;level=self.port*np.sqrt(self.gain)*self.guidepass**(self.slot-1)
        for q in range(m):
            data=np.array([self.basisin[:,(q-t)%m,F-self.slips[t,q]:2*F-self.slips[t,q]].conj()*level for t in range(self.slot)])
            def fw(x):
                z=np.zeros((self.slot,F),complex);z[:,u%F]=x;return self.causal_op(np.einsum('it,iat->at',np.fft.ifft(z,axis=-1)*F,data))
            def ad(e):return np.fft.fft(np.einsum('at,iat->it',self.causal_op(e,True),data.conj()),axis=-1)[:,u%F]
            if hasattr(self,'die'):
                from material_taper import MaterialTaper
                fw,ad=MaterialTaper.op(self,q,u)
            h=np.fft.fft(np.stack([v[q] for v in self.pumps]),axis=-1)[:,u%F]/F;pred=fw(h);err=goal[:,q]-pred if delta is None else delta[:,q].copy();reg=c.get('ridge',.001)*np.vdot(pred,pred).real/max(1e-30,np.vdot(h,h).real)
            anchor=0. if delta is None else h.copy();grad=ad(err)-reg*(h-anchor);v=grad.copy();gg=np.vdot(v,v).real
            for _ in range(c['cg_steps']):
                if gg<1e-24:break
                out=fw(v);d=gg/max(1e-30,np.vdot(out,out).real+reg*np.vdot(v,v).real);h+=d*v;err-=d*out
                grad=ad(err)-reg*(h-anchor);new=np.vdot(grad,grad).real;v=grad+new/gg*v;gg=new
            z=np.zeros((self.slot,F),complex);z[:,u%F]=h;field=np.fft.ifft(z,axis=-1)*F
            for t in range(self.slot):self.pumps[t][q]=field[t]

    def flow(self,raw,ret,mean,rng,training=False):
        data,_,fixed=self.physical_source(raw,rng,training);y,r,s=SlippingRing.flow(self,data,ret,mean,rng,training);s['mono_pJ']=fixed;return y,r,s

    def run(self,x,rng,read):
        if read%self.c['reads']==0:self.ret=None
        raw,new,s=self.flow(x,self.ret,self.mean,rng);self.ret=new if self.c['reads']>1 else None
        y,clean,self.state,soa,ase,spill=self.amplifier(raw,self.state,rng)
        return y,clean,np.array([s['mono_pJ'],s['pump_pJ'],s['mono_pJ'],soa,ase,spill,s['depletion'],0.])


def geometry(c):
    m=c['m'];k=c['k'];n=2*m*k;g=local({**c,'family':'slip','native_common':True});led=dict(g['ledger']);led['head_nonlinear_guides']=m*c.get('image_length_mm',6.)*.25
    led['head_pump_separation_and_landings']=m*(2*.35+.18+.06+2*.0381);area=sum(led.values());T=2*n*n/g['issue_ps']
    return dict(N_real=n,N_complex_teeth=m*k,site_area_mm2=area,ledger=led,layout_complete=False,physical_AWGR_radices=[],programmable_DFG_guides=m,fixed_image_guides=m,SOAs=m,
        matrix_guide_visits=m*m*k,real_MACs_per_programmable_guide_traversal=4*k,useful_real_TOPS=T,issue_ps=g['issue_ps'],TOPS_mm2=T/area,installed_TOPS_50=int(50/area)*T,installed_TOPS_100=int(100/area)*T,
        image_gap_bins=c['image_gap_bins'],pump_span_GHz=(c['image_gap_bins']+3*(k-1)+2*c.get('cg_extra_bins',3))*c['pitch'])
