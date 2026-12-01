"""Loaded whole-waveform predistortion with a finite-packet Born adjoint.

A fixed deterministic calibration set independently identifies each input
column's entire emitted optical field. Per-(output,input) bank least-squares
then corrects the *supplied optical pump pulses* by an actual linearized DFG
operator that includes finite input, differential propagation, returned
dispersion, material walk, coherent recombination, gain, optical filter and
shutter. All actual performance data come from a separate fully nonlinear
two-stage optical replay. No data measurement is needed at runtime.
"""
import numpy as np
from banked_star import HPJ
from wrappers import rotation

class BlockBorn:
    def __init__(self,op,bi,bo):
        self.op=op;self.bi=bi;self.bo=bo;c=op.c;F,L,V,fs,ns=op.f,op.L,op.passes,op.FS,op.ns
        p=self.sites=(bo*op.h+bi)*L+np.arange(L)
        xx=np.zeros((F,op.n));xx[:,bi*F:(bi+1)*F]=np.eye(F)
        ss=op.ingress(op.encode(xx))[:,p].copy()
        freq=op.freq;mid=(F-1)/2
        self.keep=op.pump_u%fs
        mask=np.ones(fs,bool);mask[self.keep]=False;self.outside=mask
        unit=2*np.pi*c['pitch']/1000
        self.qpm=[];material=getattr(op,'coupon',None)
        if material:
            from bus_material import cold,walks,pump_profile
            sd,hd=cold(material);taup,taui=walks(material);j=material.segments
            native=10**(-sd/20);prof=pump_profile(material);pulse=c.get('wavefit_material_points',3)
            eps=material.reset_fraction_error;chi=material.reset_phase_rad
        else:
            native=1.;prof=[1.];j=1;pulse=c.get('wavefit_material_points',1);taup,taui=c['walk_ps'],c['idler_walk_ps'];eps=chi=0.
        for a in range(j):
            for b in (np.arange(pulse)+.5)/pulse-.5:
                # MaterialBanks propagates the nonlinear loss symmetrically.
                tp=(b+a*eps)*taup/j;ti=(-b+(j-1-a)*eps)*taui/j
                hp=np.exp(-1j*unit*(freq-2*mid)*tp);hi=np.exp(-1j*unit*(freq-mid)*ti)
                self.qpm.append((hp,hi*native*prof[a]*np.exp(1j*a*chi)/(j*pulse)))
        # Dispersive forecasts remove constant carrier phase at chip center.
        hs=np.exp(-2j*np.pi*(freq[None,:]/op.walk_den+(freq[None,:]-mid)*op.known_s[p,None])-1j*op.return_curvature(freq,True)[p])
        hi=np.exp(-2j*np.pi*(freq[None,:]-mid)*op.known_i[p,None]-1j*op.return_curvature(freq,False)[p])
        self.signal=[];self.read=[]
        for t in range(V):
            self.signal.append(ss.astype(np.complex64))
            rem=V-1-t
            self.read.append((hi*op.di*native)**rem*(hi*op.last_di if op.final_return else 1.))
            if t<V-1:ss=np.fft.ifft(np.fft.fft(ss,axis=-1)*hs,axis=-1)*op.ds*native
        self.align=np.exp(2j*np.pi*(freq[None,:]-mid)*op.out_align[p,None])
        self.star=op.star_phase[bo,bi*L+np.arange(L)]*op.port*np.sqrt(1-op.terminal_eps**2)/(op.norm*np.sqrt(op.m))
        if op.contra and c.get('physical_duplex_aperture'):
            g=op.contra.aperture(op.u[:,None],0.,1.+op.span_delay+int(op.final_return)/op.walk_den,p).T
            floor=10**(-c['reset_db']/10);self.gate=np.sqrt(floor+(1-floor)*g*g)
        elif c.get('carry_native_tails',False):
            edge=c['edge_ps']*c['pitch']/1000;ex=edge/2;last_s=1/op.walk_den if op.final_return else 0.
            g=np.sin(rotation(op.u+ex,edge))*np.cos(rotation(op.u-1-op.span_delay-last_s-ex,edge));floor=10**(-c['reset_db']/10)
            self.gate=np.broadcast_to(np.sqrt(floor+(1-floor)*g**2),(L,ns))
        else:self.gate=np.broadcast_to(op.pumpwin,(L,ns))
        edge=c['output_shutter_ps']*c['pitch']/1000;u=(np.arange(fs)+.5)/fs
        win=(np.sin(.5*np.pi*np.minimum(1.,np.minimum(u,1-u)/edge)) if edge else np.ones(fs))*op.native_gate
        if c.get('carry_native_tails'):
            floor=10**(-c.get('output_shutter_er_db',30.)/10);self.shutter=np.full(ns,np.sqrt(floor));self.shutter[op.sl]=np.sqrt(floor+(1-floor)*win**2)
        else:self.shutter=np.zeros(ns);self.shutter[op.sl]=win
        self.receiver=np.sqrt(op.gain)*op.out_h
    def project(self,x):
        op=self.op;f=np.fft.fft(x,axis=-1);f[...,self.outside]=0;return np.fft.ifft(f,axis=-1)
    def forward(self,pp):
        op=self.op;fp=op.f;inten=np.zeros((fp,op.L,op.ns),complex)
        for t,(sig,rem) in enumerate(zip(self.signal,self.read)):
            pad=np.zeros((op.L,op.ns),complex);pad[:,op.sl]=pp[t];pump=np.fft.fft(pad,axis=-1)
            for hp,hi in self.qpm:
                wp=np.fft.ifft(pump*hp,axis=-1);j=np.fft.fft(sig.conj()*wp,axis=-1)
                inten+=j*(hi*rem)
        read=np.fft.ifft(inten*self.align,axis=-1)*self.gate
        raw=np.sum(read*self.star[None,:,None],axis=1)
        return np.fft.ifft(np.fft.fft(raw,axis=-1)*self.receiver,axis=-1)*self.shutter
    def adjoint(self,r):
        op=self.op;pre=np.fft.ifft(np.fft.fft(r*self.shutter,axis=-1)*self.receiver.conj(),axis=-1)
        arm=np.fft.fft(pre[:,None,:]*self.gate*self.star.conj()[None,:,None],axis=-1)*self.align.conj()
        answer=np.empty((op.passes,op.L,op.FS),complex)
        for t,(sig,rem) in enumerate(zip(self.signal,self.read)):
            deriv=np.zeros((op.L,op.ns),complex)
            for hp,hi in self.qpm:
                w=np.fft.ifft(arm*(hi*rem).conj(),axis=-1)
                z=np.sum(sig*w,axis=0);deriv+=np.fft.ifft(np.fft.fft(z,axis=-1)*hp.conj(),axis=-1)
            answer[t]=deriv[:,op.sl]
        return self.project(answer)

def fit(op,w,iters):
    op.pumps=np.asarray(op.pumps,dtype=complex)
    c=op.c;n=op.n;F=op.f;V=op.passes
    rg=np.random.default_rng(c.get('wavefit_seed',78193));op.wavefit_history=[]
    # Deterministic, fully populated signed calibrators with the declared
    # physical input energy. Held-out vector/matrix/device seeds are separate.
    count=min(n,c.get('wavefit_probes',n));batch=c.get('wavefit_batch',4)
    rs=.35**(c['issue_ps']/1200);mx=min(c['gain_db']+c['trim_db'],c['cap_db'])*np.log(10)/10
    eo=np.sum(abs(w.reshape(op.h,F,n))**2,axis=(1,2))*op.bright*HPJ;state=mx-rs/(1-rs)*eo*(1-1/op.gain)/c['sat_pj']
    for k in range(iters):
        x=np.linalg.qr(rg.normal(size=(n,count)))[0].T*np.sqrt(n)
        truth=op.encode(x@w.T*10**(c.get('model_target_db',.10)/20));resid=np.zeros_like(truth)
        for lo in range(0,count,batch):
            a=x[lo:lo+batch];fresh=op.encode(a);raw,_,_=op.flow(fresh,None,None,rg,True)
            _,clean,*_=op.amplifier(raw,np.broadcast_to(state,(len(a),op.h)),rg);resid[lo:lo+len(a)]=truth[lo:lo+len(a)]-clean
        # The stage sees the entire padded optical field at the next native
        # ingress. Keep it as the residual target in this model update.
        by=np.einsum('vf,vht->hft',x,resid,optimize=True)/n
        oldp=float(np.linalg.norm(op.pumps));pred_sq=0.;maxcorr=0.
        for bo in range(op.h):
         for bi in range(op.h):
            block=BlockBorn(op,bi,bo);goal=by[bo,bi*F:(bi+1)*F]
            g=block.adjoint(goal);di=g.copy();d=np.zeros_like(g);ng=float(np.vdot(g,g).real)
            alpha=None;r=goal.copy()
            for it in range(c.get('wavefit_cg',4)):
                rr=block.forward(di);dd=float(np.vdot(di,di).real)
                if dd<1e-25:break
                op_gain=float(np.vdot(rr,rr).real)/dd
                if alpha is None:alpha=c.get('wavefit_reg',.06)*op_gain
                step=ng/(dd*(op_gain+alpha));d+=step*di;r-=step*rr
                gr=block.adjoint(r)-alpha*d;new=float(np.vdot(gr,gr).real)
                di=gr+(new/max(ng,1e-25))*di;ng=new
            prior=op.pumps[:,block.sites,op.sl];fraction=np.linalg.norm(d)/max(1e-15,np.linalg.norm(prior));maxcorr=max(maxcorr,fraction)
            op.pumps[:,block.sites,op.sl]=prior+d*min(c.get('wavefit_step',.75),c.get('wavefit_clip',.22)/max(1e-14,fraction))
            pred_sq+=float(np.linalg.norm(r)**2)
        op.wavefit_history.append(dict(round=k,calibrators=count,clean_field_rms=float(np.linalg.norm(resid)/np.linalg.norm(truth)),
            maximum_program_field_step=float(maxcorr),energy_ratio_after=float((np.linalg.norm(op.pumps)/oldp)**2),predicted_linear_remaining_fraction=float(np.sqrt(pred_sq)/np.linalg.norm(by))))
