"""Material-aware finite terminal masks and loaded corrections on a staggered optical port.

The complex weak Jacobian uses actual fine-router basis responses, finite material
transit at each spatial interaction, frequency-dependent pump/idler walks, explicit
pump loss, finite terminal responses and raised native gates. Independent full
three-wave propagation handles saturation, depletion, carry and nonlinearity.
"""
import numpy as np
from scipy.linalg import hadamard
from material_tile import MaterialTile,Coupon,ModalCoupon,strength,walks,cold
from tapered_fit import TaperedFit


class MaterialTaper(TaperedFit):
    evolve=MaterialTile.evolve
    facet=MaterialTile.facet
    shift=staticmethod(MaterialTile.shift)
    pair_gain=MaterialTile.pair_gain

    def __init__(self,c,w,device):
        self.die=(ModalCoupon if 'ng_high' in c['coupon'] else Coupon)(**c['coupon'])
        self.mux_half=10**(-getattr(self.die,'native_mux_db',0.)/40)
        self.tap=c.get('material_tap',1.);self.st=self.tap**.5;self.sb=(1.-self.tap)**.5
        self.bypass=10**(-c.get('bypass_db',.025)/20)
        cc={**c,'slope':strength(self.die,25.),'router_calibration':True,'cg_steps':0}
        super().__init__(cc,w,device)
        MaterialTile.prepare_propagation(self);self.c['cg_steps']=c.get('cg_steps',12)
        self.loaded_history=[];self.fit_errors=[];self.pairs=self.quadrature()
        self.gmat=self.input(self.encode(np.eye(self.n)))/self.norm
        if self.c['cg_steps']:self.finite_fit(w)
        self.loaded_calibration(w,device,c.get('loaded_epochs',0))

    def loaded_calibration(self,w,device,epochs):
        c=self.c
        for e in range(epochs):
            rng=np.random.default_rng(device+267294+e)
            if (self.n&(self.n-1))==0:
                x=hadamard(self.n)*rng.choice([-1,1],size=self.n);x=x[:,rng.permutation(self.n)]
            else:x=np.linalg.qr(rng.normal(size=(self.n,self.n)))[0]*np.sqrt(self.n)
            target=self.encode(x@w.T);actual=np.empty_like(target)
            for k in range(0,len(x),8):
                now=self.encode(x[k:k+8]);v=len(now)
                raw,_,_=self.flow(now,None,None,rng,training=True)
                st=np.full((v,self.m),min(self.c['cap_gain'],self.c['gain']+self.c['trim'])*np.log(10)/10)
                _,clean,_,_,_,_=self.amplifier(raw,st,rng);actual[k:k+v]=clean
            res=target-actual;self.loaded_history.append(float(np.linalg.norm(res)/np.linalg.norm(target)))
            bias=np.einsum('ab,aqt->bqt',x,res)/len(x)
            self.finite_fit(w,c.get('loaded_step',.50)*bias)

    def quadrature(self):
        c=self.c;d=self.die;seg=d.segments;v=c['slices'];tp,ti=walks(d);unit=c['pitch']/1000/seg
        f=self.material_f;out={}
        for a in range(seg):
            for j in range(v):
                z=(j+.5)/v-.5;loss=d.high_db_cm*d.length_mm/10*(a+(j+.5)/v)/seg+a*d.reset_high_db
                atten=10**(-loss/20)*np.exp(1j*a*d.reset_phase_rad)/(seg*v)
                xp=(z+a*d.reset_fraction_error)*tp*unit
                xi=(-z+(seg-1-a)*d.reset_fraction_error)*ti*unit
                key=(xp,xi);out[key]=out.get(key,0.)+atten
        for (xp,xi),amp in out.items():
            yield_=(np.exp(-2j*np.pi*(f-self.p_center)*xp),np.exp(-2j*np.pi*(f-self.i_center)*xi),amp)
            out[(xp,xi)]=yield_
        return tuple(out.values())

    def put(self,x):
        fs=self.fs;z=np.zeros((*x.shape[:-1],3*fs),complex);z[...,fs:2*fs]=x;return z

    def op(self,q,rel):
        m,d,fs=self.m,self.d,self.fs;slot=self.slot;c=self.c
        act=10**(-cold(self.die)[0]/20);path=self.tap*act*(self.tap*act+(1-self.tap)*self.bypass)**(slot-1)
        inputs=[]
        for t in range(0 if hasattr(self,'linear_slip_inputs') else m*self.tours):
            g=(q-t)%m
            for l in range(d):
                j=t*d+l;s=self.gmat[:,g]
                if l:s=np.fft.ifft(np.fft.fft(s,axis=-1)*self.dshift[l],axis=-1)
                trans=self.guidepass**(slot-1)*self.port*np.sqrt(self.gain)*path
                if d>1:trans*=10**(-c['phase_loss_db']*j/20)
                inputs.append(s.conj()*trans)
        a=np.stack(inputs) if not hasattr(self,'linear_slip_inputs') else self.linear_slip_inputs(q,path)
        sl=slice(fs,2*fs)
        def fwd(u):
            pc=np.zeros((slot,fs),complex);pc[:,rel%fs]=u
            P=np.fft.fft(self.put(np.fft.ifft(pc,axis=-1)*fs),axis=-1)
            z=np.zeros((a.shape[1],3*fs),complex)
            for dp,di,amp in self.pairs:
                p=np.fft.ifft(P*dp,axis=-1)[:,sl]
                raw=np.einsum('it,iat->at',p,a)
                z+=amp*di*np.fft.fft(self.put(raw),axis=-1)
            return self.causal_op(np.fft.ifft(z,axis=-1)[:,sl])
        def adj(z):
            Y=np.fft.fft(self.put(self.causal_op(z,True)),axis=-1)
            v=np.zeros((slot,3*fs),complex)
            for dp,di,amp in self.pairs:
                y=np.fft.ifft((amp*di).conj()*Y,axis=-1)[:,sl]
                p=np.einsum('at,iat->it',y,a.conj());v+=dp.conj()*np.fft.fft(self.put(p),axis=-1)
            x=np.fft.ifft(v,axis=-1)[:,sl]
            return np.fft.fft(x,axis=-1)[:,rel%fs]
        return fwd,adj

    def finite_fit(self,w,correction=None):
        c=self.c;fs=self.fs;extra=c.get('cg_extra_bins',4);target=self.encode(w.T)
        rel=np.arange(-extra,self.fmax+self.k+extra)
        if 2*self.fmax+2*extra+1>c.get('pump_cap',516) or (2*self.fmax+2*extra)*c['pitch']>6500:raise ValueError('Material pump program exceeds aperture')
        for q in range(self.m):
            forward,adjoint=self.op(q,rel)
            coef=np.fft.fft(np.stack([v[q] for v in self.pumps]),axis=-1)[:,rel%fs]/fs
            y=forward(coef);res=target[:,q]-y if correction is None else correction[:,q].copy();norm=np.linalg.norm(target[:,q]);before=np.linalg.norm(res)/norm
            ridge=c.get('ridge',.001)*np.vdot(y,y).real/max(1e-30,np.vdot(coef,coef).real)
            anchor=0. if correction is None else coef.copy()
            gr=adjoint(res)-ridge*(coef-anchor);p=gr.copy();gg=np.vdot(gr,gr).real
            for _ in range(c['cg_steps']):
                if gg<1e-24:break
                a=forward(p);step=gg/max(1e-30,np.vdot(a,a).real+ridge*np.vdot(p,p).real)
                coef+=step*p;res-=step*a
                gr=adjoint(res)-ridge*(coef-anchor);n=np.vdot(gr,gr).real;p=gr+n/gg*p;gg=n
            self.fit_errors.append((float(before),float(np.linalg.norm(res)/norm)))
            spec=np.zeros((self.slot,fs),complex);spec[:,rel%fs]=coef;wave=np.fft.ifft(spec,axis=-1)*fs
            for i in range(self.slot):self.pumps[i][q]=wave[i]
