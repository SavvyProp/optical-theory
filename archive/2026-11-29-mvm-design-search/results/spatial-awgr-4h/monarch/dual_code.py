"""Finite loaded DFG cascade with chart-equivalent z/z* dual-subcomb on every rail.

One programmable DFG per rail, no input conjugator, same redundant optical
encoding at output. Both lobe responses, external 2T guard split, timed
departures, depleted pools, the common restoring SOA, and full outgoing
waveforms enter the independent next stage. Only local reported gain uses a dual.
"""
import math,numpy as np
from scipy.linalg import hadamard
from tile_packet import Tile,band,group_delay
from slipping_ring import SlippingRing
from tapered_fit import TaperedFit
from iq_pair import decompose,iq
from local_area import local
from serial_layout import balanced_issues

class DualCode(SlippingRing):
    causal_op=TaperedFit.causal_op
    def compile(self,W):
        c=self.c;m=self.m;k=self.k;F=self.fs;D=c['phase_visits'];self.d=D;self.slot=m*D;den=c['den'];self.shiftbins=F//den;self.txlevel=2**-.5;self.copies=2
        if F%den or D>den:raise ValueError('Fixed seam does not fit a 2T physical guard')
        self.address=np.r_[np.arange(k),c['replica_offset']+c['replica_stride']*np.arange(k)]
        biggest=max(self.address);self.fmax=int(biggest);self.frequencies=np.tile(self.address,(m,1))
        if 2*biggest*c['pitch']>6500 or 2*biggest+1>c.get('pump_cap',516):raise ValueError('Physical high-comb aperture exceeded')
        if F<6*biggest+4*k:raise ValueError('Numerical frame lacks full first-order exterior')
        ts=np.arange(self.slot)[:,None];q=np.arange(m)[None,:];p=(q-ts)%m;crossings=(p+ts-q)//m;a=c.get('alternating_seam_fraction',0.);at=np.r_[0.,np.cumsum(1+a*np.array(c['seam_word']))] if 'seam_word' in c else np.arange(D+1)+(np.arange(D+1)%2)*a
        sh=at[crossings]*F/den
        if np.max(abs(sh-np.rint(sh)))>1e-9:raise ValueError('Numerical sampling must resolve both physical seam delays')
        self.slips=np.rint(sh).astype(int)
        # At most one extra A/B switch transit per full flow around the M sites.
        if a:self.guidepass*=10**(-c.get('seam_excess_loss_db',.18)/(20*m))
        def transfer(f,n):
            # Two separated passive cell passbands. Each analytic component is
            # causal before the common reference delay. Normalize supremum to
            # preserve passivity even in overlapping transition bands.
            centers=[(k-1)/2,(self.address[k]+self.address[-1])/2];widths=[(k-1)/2+c['bwp'],(self.address[-1]-self.address[k])/2+c['bwp']]
            delays=[group_delay(b,n) for b in widths];align=max(delays)
            def raw(axis):
                h=np.zeros(len(axis),complex)
                for fc,b,dt in zip(centers,widths,delays):
                    h+=band(axis-fc,1,b,n,0.)*np.exp(-2j*np.pi*(axis-fc)*(align-dt))
                return h
            grid=np.linspace(-F/2,F/2,8*F,endpoint=False);amp=max(1.,np.max(abs(raw(grid))))
            h=raw(f)/amp*np.exp(2j*np.pi*f*align)*10**(-c.get('dual_selector_db',.45)/20)
            return h
        ax=self.axis;ext=np.fft.fftfreq(self.periods*F)*F
        self.fband=transfer(ax,c['order']);self.post=transfer(ax,c['after_order']);self.extband=transfer(ext,c['order']);self.extpost=transfer(ext,c['after_order'])
        lo,hi=self.address[:k],self.address[k:]
        self.u=np.unique((self.address[:,None]+self.address).ravel());extra=c.get('cg_extra_bins',0)
        if extra:self.u=np.unique((self.u[:,None]+np.arange(-extra,extra+1)).ravel())
        self.pumps=list(np.zeros((self.slot,m,F),complex));self._weight=W

    def __init__(self,c,W,device):
        super().__init__({**c,'wrapper':'duplicate','seam':True,'loaded_epochs':0,'cg_steps':0},W,device);k=self.k;n=self.n;F=self.fs;m=self.m
        self.c.update(cg_steps=c.get('cg_steps',4),reads=c['reads']);self.env=self.edge(F,c.get('native_edge_ps',1.5));self.env/=np.sqrt(np.mean(self.env**2));self.gate=self.edge(F,c.get('output_shutter_edge_ps',1.5))
        self.tones=np.exp(2j*np.pi*self.address[:,None]*np.arange(F)[None,:]/F)*self.env;V=self.tones;self.dual=V.conj().T@np.linalg.inv(V@V.conj().T)
        self.seed(W);self.basisin=self.extended(self.encode(iq(np.eye(2*n))))/self.norm;self.fit(W);self.training=[]
        rng=np.random.default_rng(device+8807)
        for _ in range(c.get('joint_epochs',0)):
            xx=hadamard(2*n)*rng.choice([-1,1],2*n) if not 2*n&(2*n-1) else np.linalg.qr(rng.normal(size=(2*n,2*n)))[0]*np.sqrt(2*n)
            xx=xx[:,rng.permutation(2*n)];sent=self.encode(iq(xx));truth=self.encode(iq(xx@W.T));actual=np.empty_like(truth)
            for j in range(0,2*n,8):
                x=sent[j:j+8];raw,_,_=self.flow(x,None,None,rng,True);st=np.full((len(x),m),min(30.,c['gain']+c['trim'])*np.log(10)/10);actual[j:j+len(x)]=self.amplifier(raw,st,rng)[1]
            e=truth-actual;self.training.append(float(np.linalg.norm(e)/np.linalg.norm(truth)));self.fit(W,c.get('loaded_step',.65)*np.einsum('ba,bqt->aqt',xx,e)/(2*n))
        self.c['trim']+=c.get('deployment_trim_db',0.);self.state=np.full((1,m),min(30.,self.c['gain']+self.c['trim'])*np.log(10)/10)
        self.ret=None;self.mean=self.flow(self.encode(np.zeros((1,n))),None,None,rng,True)[1]
        mask=np.array(self.pumps);Z=np.fft.fft(mask,axis=-1)/F;en=abs(Z)>max(1e-12,abs(Z).max()*1e-9);num=en.any(axis=(0,1));self.source_support=dict(max_per_mask=int(en.sum(axis=2).max()),unique_global=int(num.sum()),span_bins=int(self.u[-1]-self.u[0]),written_complex_addresses=int(en.sum()),weighted_peak=float(abs(mask).max()))
    def encode(self,x):
        z=x.reshape(-1,self.m,self.k);return np.einsum('vmk,kt->vmt',np.concatenate([z,z.conj()],axis=2),self.tones)/np.sqrt(2)
    def decode(self,x):
        a=x@self.dual;k=self.k;return ((a[:,:,:k]+a[:,:,k:].conj())/np.sqrt(2)).reshape(len(x),self.n)
    def seed(self,W):
        A,B=decompose(W);k=self.k;m=self.m;F=self.fs;D=self.d;c=self.c;addr=self.address
        g=c.get('dual_guard',0);retain=set(np.r_[np.arange(-g,k+g),np.arange(addr[k]-g,addr[-1]+g+1)].tolist())
        ix={int(a):j for j,a in enumerate(addr)};Z=np.zeros((self.slot,m,F),complex);sums=np.unique((addr[:,None]+addr).ravel());self.peak_weak_loss=0.
        base=self.txlevel*self.port**2*np.sqrt(self.gain)*self.guidepass**(self.slot-1)
        for q in range(m):
            for p in range(m):
                a=A[q*k:q*k+k,p*k:p*k+k];b=B[q*k:q*k+k,p*k:p*k+k];w=np.block([[b,a],[a.conj(),b.conj()]])
                times=(q-p)%m+m*np.arange(D)
                for u in sums:
                    ids=np.array([j for j,fr in enumerate(addr) if u-fr in retain]);fr=addr[ids];rr=u-fr;V=np.exp(2j*np.pi*fr[:,None]*self.slips[times,q][None,:]/F);goal=np.zeros(len(ids),complex)
                    for h,r in enumerate(rr):
                        if int(r) in ix:goal[h]=w[ix[int(r)],ids[h]]/(base*self.fband[r%F]*self.post[r%F])
                    z=np.linalg.pinv(V,rcond=1e-7)@goal;Z[times,q,u%F]=z;self.peak_weak_loss=max(self.peak_weak_loss,float(np.max(abs(V@z-goal))))
        self.pumps=list(np.fft.ifft(Z,axis=-1)*F)
    def fit(self,W,delta=None):
        from twin_slip import TwinSlip
        return TwinSlip.fit_real(self,W,delta)
    def run(self,x,rng,read):
        if read%self.c['reads']==0:self.ret=None
        raw,ret,stats=self.flow(x,self.ret,self.mean,rng);self.ret=ret if self.c['reads']>1 else None
        y,clean,self.state,soa,ase,spill=self.amplifier(raw,self.state,rng)
        return y,clean,np.array([0.,stats['pump_pJ'],0.,soa,ase,spill,stats['depletion'],0.])

def geometry(c):
    m=c['m'];n=2*m*c['k'];g=local({**c,'family':'slip','native_common':True});led=dict(g['ledger'])
    led['additional_dual_band_selector']=led['pre_SOA_rail_filters']+led['post_SOA_rail_filters']+m*.40
    if c.get('alternating_seam_fraction',0.):
        led['two_state_seam_gates_and_trim']=2*c.get('gate_mm',1.9)*.25+.06
        led['two_state_seam_differential_delay']=2*c['alternating_seam_fraction']*1000/c['pitch']/c['phase_visits']*.135*.12
    area=sum(led.values());vis=m*c['phase_visits'];pack=c.get('pack',2);sp,start=balanced_issues(vis+1,c['clock_ps'],pack);issue=sum(sp)/len(sp);tops=2*n*n/issue
    return dict(N_real=n,N_complex_teeth=m*c['k'],physical_native_teeth=2*m*c['k'],site_area_mm2=area,ledger=led,physical_AWGR_radices=[],programmable_DFG_guides=m,fixed_image_guides=0,
        SOAs=m,issue_ps=issue,issue_pattern_ps=sp,useful_real_TOPS=tops,TOPS_mm2=tops/area,matrix_guide_visits=m*vis,real_MACs_per_programmable_guide_traversal=n*n/(m*vis),
        optical_boundary='Every rail consumes and emits both z and its conjugate on two unequal-pitch subcombs; each carries half of the incoming optical energy.',
        selector='Continuous two-band bounded passive transfer. Two selectors per native SOA, targets for physical synthesis.',layout_complete=False)
