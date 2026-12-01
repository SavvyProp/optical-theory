"""Wide real MVM with ONE programmable DFG bank and a mirrored input band.

A single-tone nondegenerate DFG head retains both original signal and its
frequency-reflected conjugate. They occupy separate spectral bands of the same
rotating signal register. Two independent bands in each programmable pump
produce both terms of A z + B conjugate(z) in one stationary native idler.
All unintended cross-products and pump/signal/idler backaction propagate.
"""
import numpy as np
from scipy.linalg import hadamard
from tile_packet import Tile
from tapered_fit import TaperedFit
from conjugate_linear import DoubleDFG
from iq_pair import decompose,iq
from local_area import local


class TwinBand(TaperedFit):
    return_both=True
    configure_image=DoubleDFG.configure_image
    filt=staticmethod(DoubleDFG.filt)
    image=DoubleDFG.image

    def __init__(self,c,W,device):
        A,B=decompose(W);self.active_input=None;self.kappa=c['image_conversion'];self.mono=np.arcsinh(self.kappa)
        self.bridge=10**(-c.get('image_selector_db',.45)/20);self.gap=c.get('image_gap_bins',14)
        if 'coupon' in c:
            from material_tile import ModalCoupon,strength
            self.die=ModalCoupon(**c['coupon']);center=(max(c.get('offsets',[(c['m']-1)*c['stride']]))+c['k']-1)/2 if c.get('temporal_iq') and not c.get('separate_color_time') else -self.gap/2
            c={**c,'slope':strength(self.die,25.),'pump_center_bins':center+(c['k']-1)/2}
            self.mux_half=10**(-self.die.native_mux_db/40);self.tap=c.get('material_tap',1.);self.st=self.tap**.5;self.sb=(1-self.tap)**.5;self.bypass=10**(-c.get('bypass_db',.025)/20)
        super().__init__({**c,'cg_steps':0},B,device);self.configure_image(c)
        if hasattr(self,'die'):
            from material_tile import MaterialTile
            from material_taper import MaterialTaper
            MaterialTile.prepare_propagation(self);self.pairs=MaterialTaper.quadrature(self)
        self.c['cg_steps']=c.get('cg_steps',10);self.extra=c.get('cg_extra_bins',3)
        if self.d!=1 or self.tours!=1:raise ValueError('Twin-band pilot requires one visit per local group')
        if not c.get('temporal_iq') and self.gap<self.k+2*self.extra:raise ValueError('Independently programmable pump subbands overlap')
        if (2*self.fmax+2*self.extra if c.get('temporal_iq') and not c.get('separate_color_time') else self.gap+3*self.fmax+2*self.extra)>min(c.get('pump_cap',516)-1,6500/c['pitch']):raise ValueError('Total physical pump spectrum exceeds source aperture')
        if self.fs/2<(self.fmax+self.k if c.get('temporal_iq') else 2*self.fmax+self.gap+2*self.k):raise ValueError('FFT too small for even first-order cross products')
        self.mirror=np.exp(-2j*np.pi*self.gap*np.arange(self.fs)/self.fs);self.training=[]
        lo=np.arange(-self.gap-self.fmax-self.extra,-self.gap+self.k+self.extra);hi=np.arange(-self.extra,self.fmax+self.k+self.extra);self.bins=np.unique(np.r_[lo,hi]);
        if c.get('temporal_iq'):
            self.slot=2*self.m
            if not c.get('separate_color_time'):
                self.bins=hi;self.mirror=np.exp(2j*np.pi*self.fmax*np.arange(self.fs)/self.fs)
        self.seed(A,B)
        n=self.n;rng=np.random.default_rng(device+913417);x=self.encode(iq(np.eye(2*n)));small=1e-4;sig,_,_=self.composite(x*small,rng,True);self.inputs=np.asarray(sig)/(small*self.norm);self.gmat=self.inputs
        self.fit_real(W)
        for e in range(c.get('joint_epochs',0)):
            if 2*n&(2*n-1):rX=np.linalg.qr(rng.normal(size=(2*n,2*n)))[0]*np.sqrt(2*n)
            else:rX=hadamard(2*n)*rng.choice([-1,1],2*n);rX=rX[:,rng.permutation(2*n)]
            inp=self.encode(iq(rX));truth=self.encode(iq(rX@W.T));actual=np.empty_like(truth)
            for b in range(0,2*n,8):
                x=inp[b:b+8];raw,_,_=self.flow(x,None,None,rng,training=True);st=np.full((len(x),self.m),min(c.get('cap_gain',30.),c['gain']+c['trim'])*np.log(10)/10)
                actual[b:b+len(x)]=self.amplifier(raw,st,rng)[1]
            res=truth-actual;self.training.append(float(np.linalg.norm(res)/np.linalg.norm(truth)));bias=np.einsum('ba,bqt->aqt',rX,res)/(2*n)
            self.fit_real(W,c.get('loaded_step',.6)*bias)
        self.c['trim']+=c.get('deployment_trim_db',0.);self.reservoirs=[None]*max(1,min(c.get('reservoir_interleave',1),c['reads']))
        self.mean=self.flow(self.encode(np.zeros((1,n))),None,None,rng,training=True)[1]
        if c.get('strict_source',True):
            spec=np.fft.fft(np.array(self.pumps),axis=-1)/self.fs;active=abs(spec)>max(1e-12,abs(spec).max()*1e-9)
            keep=np.fft.ifft(np.fft.fft(np.array(self.pumps)-self.refamp*np.array(self.mean),axis=-1)*active,axis=-1)
            self.mean=list((np.array(self.pumps)-keep)/self.refamp)
            addr=set();axis=np.rint(self.axis).astype(int)
            for q in range(self.m):addr.update((self.offsets[q]+axis[active[:,q].any(axis=0)]).tolist())
            self.source_support=dict(max_per_mask=int(active.sum(axis=2).max()),unique_global=len(addr),span_bins=max(addr)-min(addr),written_complex_addresses=int(active.sum()),weighted_peak=float(np.abs(self.pumps).max()))
        self.gain_state=np.full((1,self.m),min(self.c['cap_gain'],self.c['gain']+self.c['trim'])*np.log(10)/10)

    def seed(self,A,B):
        m,k,F=self.m,self.k,self.fs;fr=self.freqs.ravel();n=self.n
        H=self.awgr.transfer(fr)[:,self.wire[np.arange(n)//k],np.arange(n)]
        base=self.txlevel*self.port**2*np.sqrt(self.gain)*self.guidepass**(m-1);native=self.native_phase.ravel();c=self.c
        self.pumps=np.zeros((self.slot,m,F),complex)
        # In the image arm the fixed head's pump phase conjugates the measured
        # inlet transfer, and the downstream DFG conjugates it back again.
        time_encoded=c.get('temporal_iq',False)
        image_origin=self.fmax if time_encoded and not c.get('separate_color_time') else -self.gap
        for b,(f,Hin,wi,tau,conjugate) in enumerate([(fr,H,B,np.cosh(self.mono)*self.pre_tau,True),(image_origin-fr,H.conj(),A,self.kappa*self.bridge*self.pre_tau,False)]):
            for u in np.unique((f[:,None]+np.arange(k)).ravel()):
                rr=u-f;ix=np.flatnonzero((rr>=0)&(rr<k));r=rr[ix];M=Hin[:,ix].conj().T;inv=np.linalg.pinv(M,rcond=1e-8)
                for q in range(m):
                    ph=self.native_phase[q,r]*(native[ix] if conjugate else native[ix].conj());desired=wi[q*k+r,ix]*ph/(base*tau*self.fband[r]*self.post[r]);group_times=(q-np.arange(m))%m
                    if time_encoded:
                        path=np.array([self.factor(int(t),b) for t in group_times]);scaled=(inv@desired)*self.guidepass**(m-1)/path
                        self.pumps[2*group_times+b,q,u%F]=scaled
                    else:self.pumps[group_times,q,u%F]=inv@desired
        self.pumps=list(np.fft.ifft(self.pumps,axis=-1)*F)

    def composite(self,raw,rng,training):
        s,i,cost=self.image(raw,rng,training)
        return s*self.c.get('retained_signal_amplitude',1.)+i*self.mirror,s,cost

    def input(self,raw):return self.active_input if self.active_input is not None else Tile.input(self,raw)

    def fit_real(self,W,delta=None):
        n=self.n;m=self.m;F=self.fs;c=self.c;bx=self.bins;target=self.encode(iq(W.T));level=self.port*np.sqrt(self.gain)*self.guidepass**(m-1)
        for q in range(m):
            if c.get('temporal_iq'):
                inside=self.slot_inputs(q)*self.port*np.sqrt(self.gain)
            else:inside=self.inputs[:,(q-np.arange(m))%m].transpose(1,0,2).conj()*level
            def fw(a):
                sp=np.zeros((self.slot,F),complex);sp[:,bx%F]=a;wave=np.fft.ifft(sp,axis=-1)*F
                return self.causal_op(np.einsum('it,iat->at',wave,inside))
            def adj(e):return np.fft.fft(np.einsum('at,iat->it',self.causal_op(e,True),inside.conj()),axis=-1)[:,bx%F]
            if hasattr(self,'die'):
                from material_taper import MaterialTaper
                fw,adj=MaterialTaper.op(self,q,bx)
            coeff=np.fft.fft(np.stack([p[q] for p in self.pumps]),axis=-1)[:,bx%F]/F;z=fw(coeff);res=target[:,q]-z if delta is None else delta[:,q].copy()
            ridge=c.get('ridge',.001)*np.vdot(z,z).real/max(1e-30,np.vdot(coeff,coeff).real);anchor=0. if delta is None else coeff.copy()
            g=adj(res)-ridge*(coeff-anchor);p=g.copy();gg=np.vdot(g,g).real
            for _ in range(c['cg_steps']):
                if gg<1e-24:break
                a=fw(p);step=gg/max(1e-30,np.vdot(a,a).real+ridge*np.vdot(p,p).real);coeff+=step*p;res-=step*a
                g=adj(res)-ridge*(coeff-anchor);new=np.vdot(g,g).real;p=g+new/gg*p;gg=new
            sp=np.zeros((self.slot,F),complex);sp[:,bx%F]=coeff;wave=np.fft.ifft(sp,axis=-1)*F
            for t in range(self.slot):self.pumps[t][q]=wave[t]

    @staticmethod
    def shift(x,phase):return np.fft.ifft(np.fft.fft(x,axis=-1)*phase,axis=-1)

    def put(self,x):
        F=self.fs;v=np.zeros((*x.shape[:-1],3*F),complex);v[...,F:2*F]=x;return v

    def facet(self,s,i,phase):
        from material_tile import MaterialTile
        return MaterialTile.facet(self,s,i,phase)

    def evolve(self,s,i,p):
        if hasattr(self,'die'):
            from material_tile import MaterialTile
            MaterialTile.evolve(self,s,i,p)
        else:Tile.evolve(self,s,i,p)

    def flow(self,raw,ret,mean,rng,training=False):
        s,_,mono=self.composite(raw,rng,training);self.active_input=s
        try:y,z,stats=Tile.flow(self,raw,ret,mean,rng,training)
        finally:self.active_input=None
        stats['mono_pJ']=mono;return y,z,stats

    def run(self,x,rng,read):
        phase=read%self.c['reads'];key=phase%len(self.reservoirs)
        if phase<len(self.reservoirs):self.reservoirs[key]=None
        y,new,s=self.flow(x,self.reservoirs[key],self.mean,rng);self.reservoirs[key]=new if self.c['reads']>1 else None
        if self.c.get('issue_pattern_ps'):self.c['issue_ps']=self.c['issue_pattern_ps'][read%len(self.c['issue_pattern_ps'])]
        y,clean,self.gain_state,soa,ase,spill=self.amplifier(y,self.gain_state,rng)
        return y,clean,np.array([s['mono_pJ'],s['pump_pJ'],s['mono_pJ'],soa,ase,spill,s['depletion'],0.])


def geometry(c):
    a=local({**c,'family':'taper','gate_mm':c.get('gate_mm',1.9),'pack':c.get('pack',2)});m=c['m'];cost=dict(a['ledger']);L=c.get('image_length_mm',6.)
    cost.update(fixed_conjugator_guides=m*L*.25,head_pump_separation_and_rails=m*(2*.35+.06+.12),head_pump_facets=2*m*.0381)
    area=sum(cost.values());n=2*m*c['k'];tops=2*n*n/a['issue_ps']
    return dict(N_real=n,N_complex_teeth=n//2,site_area_mm2=area,ledger=cost,layout_complete=False,programmable_DFG_guides=m,fixed_image_guides=m,SOAs=m,physical_AWGR_radices=a['radices'],
        issue_ps=a['issue_ps'],useful_real_TOPS=tops,TOPS_mm2=tops/area,pump_facets=4*m,physical_real_MACs=n**2,programmable_guide_traversals=m*m,
        real_MACs_per_programmable_guide_traversal=n**2/(m*m),fixed_head_traversals=m,global_pump_span_GHz=(c['image_gap_bins']+3*((m-1)*c['stride']+c['k']-1)+2*c['cg_extra_bins'])*c['pitch'])
