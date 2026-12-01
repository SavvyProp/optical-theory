"""Two cyclic wavelength routers, broadband signal and idler registers, same comb at both ends."""
import math
import numpy as np
from packet import Packet, HPJ, jitter, propagate, make_matrix
from wrappers import WrappedRouter,rotation


def router(freq, modulus, ports, xt_db, seed):
    # Mean common flight removed at the packet clock. Random unitary mixing
    # of neighboring output paths gives a passive, reciprocal static imperfection.
    f=freq[None,None,:];m=np.arange(modulus)[:,None,None];a=np.arange(modulus)[None,:,None]
    H=np.exp(-2j*np.pi*m*(f-a)/modulus).mean(axis=0)*np.exp(2j*np.pi*freq*(modulus-1)/(2*modulus))
    if xt_db < 100:
        rng=np.random.default_rng(seed);A=rng.normal(size=(modulus,modulus))+1j*rng.normal(size=(modulus,modulus))
        A=A-A.conj().T;np.fill_diagonal(A,0);A*=10**(-xt_db/20)/np.sqrt(np.mean(abs(A[~np.eye(modulus,dtype=bool)])**2))
        mix=np.linalg.solve(np.eye(modulus)-.5*A,np.eye(modulus)+.5*A)
        H=mix@H
    return H[:ports]


class CRT(Packet):
    def __init__(self,c):
        super().__init__(c);P=self.P=c.get('mod_in',8);self.coarse_case=c.get('coarse_output',False);R=self.R=(8 if self.coarse_case else c.get('mod_out',9));n=self.n
        self.grid=np.arange(n) if not c.get('punctured',False) else np.array([f for f in range(P*R) if f%R<P])[:n]
        self.tone=np.exp(2j*np.pi*self.grid[:,None]*self.u)*self.env
        self.color=self.grid//8 if self.coarse_case else self.grid%R
        self.outputs=O=int(np.max(self.color))+1
        self.stations=S=max(P,O);self.sgroups=[np.flatnonzero(self.grid%P==a) for a in range(P)]
        self.igroups=[np.flatnonzero(self.color==j) for j in range(O)]
        self.idx=(np.arange(self.fs)*self.span)%self.ns
        self.sl=slice(self.pad*self.fs,(self.pad+1)*self.fs)
        self.si=router(self.f,P,P,c.get('fine_xt',120),c.get('device',907))
        self.out_freq=(self.f-3.5)/8 if self.coarse_case else self.f
        self.ro=router(self.out_freq,R,O,c.get('out_xt',120),c.get('device',907)+14)
        # Demux/cyclic mux transfer identical to a true finite tapped-delay device.
        self.fin=np.exp(2j*np.pi*self.grid*(P-1)/(2*P))
        self.fout=np.exp(2j*np.pi*self.grid*(R-1)/(2*R))
        maxf=self.grid[-1];pad=c.get('terminal_pad',3);roll=2.
        self.terminal=np.sin(.5*np.pi*np.clip(((maxf+1)/2+pad+roll/2-np.abs(self.f-maxf/2))/roll,0,1))
        self.pg=c.get('pump_guard',0);self.pumpwin=(self.u>=-self.pg)&(self.u<self.L+self.pg)
        self.wrap_amp=1/math.sqrt(c.get('input_copies',2)*c.get('output_folds',2)) if c.get('cyclic',True) else 1.
        self.freq_input=self.grid[None,:];self.freq_output=self.grid[:,None]
        self.rot='signal' if self.coarse_case else c.get('rotate','idler')
        if self.rot=='signal' and P!=O: raise ValueError('Reversing rotation supported for equal active groups')
        self.biases=None
        self.real_ports=c.get('physical_wrap',False)
        if self.real_ports:
            nr=c.get('device',907)
            self.imix=router(np.arange(P),P,P,c.get('fine_xt',120),nr)/np.exp(2j*np.pi*np.arange(P)*(P-1)/(2*P))
            self.omix=router(np.arange(R),R,R,c.get('out_xt',120),nr+14)/np.exp(2j*np.pi*np.arange(R)*(R-1)/(2*R))
            self.si*=np.exp(-2j*np.pi*self.f*(P-1)/(2*P));self.ro*=np.exp(-2j*np.pi*self.out_freq*(R-1)/(2*R))
            self.fin[:]=1;self.fout[:]=1
            if c.get('star_output',False):
                # A single balanced combiner with one short physical delay per
                # input. There is no spectral filtering inside this component.
                self.omix=np.eye(R,dtype=complex)
                self.ro=np.exp(-2j*np.pi*np.arange(R)[:,None]*self.f/(R*8))/np.sqrt(R)

            T=1000/c.get('spacing_ghz',25);edge=c.get('edge_ps',1.5)
            self.wi=WrappedRouter(P,self.fs,T,edge,c.get('wrap_input','active'))
            self.wo=WrappedRouter(R,self.fs,T,edge,c.get('wrap_output','active'),8 if self.coarse_case else 1,3.5 if self.coarse_case and not c.get('star_output') else 0.,c.get('star_output',False))
            if c.get('wrap_output')=='short FIR':
                md=(R-1)*self.fs//(2*R*self.wo.step)
                self.ro*=np.exp(2j*np.pi*self.f*md/self.fs)
            self.wrap_amp=self.wi.init_amp*self.wo.init_amp
            if c.get('ingress_delays',False):
                self.wrap_amp=self.wi.init_amp
                self.delays=np.arange(P)/64
                self.clock_shift=(.5*(1/P-self.delays[-1]) if c.get('center_capture',False) else 0.)
                self.partial=c.get('input_radix',1 if c.get('splitter_input',False) else P)
                if self.partial!=P:
                    g=self.partial;h=P//g
                    if P%g:raise ValueError('Partial router radix must divide eight')
                    self.partial_mix=router(np.arange(g),g,g,c.get('fine_xt',120) if g>1 else 120,nr)/np.exp(2j*np.pi*np.arange(g)*(g-1)/(2*g))
                    filt=router(self.f,g,g,c.get('fine_xt',120) if g>1 else 120,nr)*np.exp(-2j*np.pi*self.f*(g-1)/(2*g))
                    self.si=filt[np.arange(P)%g]*np.exp(-2j*np.pi*(np.arange(P)//g)[:,None]*self.f/P)/np.sqrt(h)
                self.si*=np.exp(-2j*np.pi*self.f*self.clock_shift)

                if c.get('star_qpm','common')=='common': self.site_mid=np.full(P,self.grid.mean())


    def facet(self,s,i,side,rng=None):
        c=self.cfg;amp=10**(-c.get('isolation_db',300)/20)
        shape=(1,self.P)+(1,)*(s.ndim-2)
        phi=.67*np.arange(self.P).reshape(shape)
        if side:phi=phi+np.pi+c.get('facet_offset',.7)
        if side and rng is not None:phi=phi+rng.normal(0,c.get('facet_jitter',.03),size=(len(s),self.P)+(1,)*(s.ndim-2))
        v=amp*np.exp(1j*phi);d=math.sqrt(1-amp**2)
        return d*s-v.conj()*i,v*s+d*i

    def leakage(self):
        # Optical carrier is conserved at a polarizing/mode-router imperfection.
        # With real input data this direct transfer can be subtracted from the
        # conjugating programmed operator, at a real cost in additional drive.
        P=self.P;S=self.stations;idx=self.grid*self.span
        s=np.zeros((1,S,self.n),complex);s[0,:P]=self.si[:,idx]
        delayed=self.cfg.get('ingress_delays',False)
        if delayed:s[0,:P]*=np.exp(-2j*np.pi*self.delays[:,None]*self.grid)
        i=np.zeros_like(s)
        for t in range(S):
            ss,ii=self.facet(s[:,:P],i[:,:P],False)
            s[:,:P],i[:,:P]=self.facet(ss,ii,True)
            if t<S-1:
                if self.rot=='idler':i=np.roll(i,1,axis=1)
                else:
                    s=np.roll(s,1,axis=1)
                    if delayed:s*=np.exp(-2j*np.pi*(self.delays-np.roll(self.delays,1))[:,None]*self.grid)
                s*=self.ds;i*=self.di
        if self.rot=='idler':i=np.roll(i,1,axis=1)
        h=i[0,:self.outputs].sum(axis=0)/np.sqrt(P) if delayed else (i[0,:self.outputs]*self.ro[:,idx]).sum(axis=0)
        return h*self.port**2*self.wrap_amp*np.sqrt(self.gain)

    def program(self,w):
        c=self.cfg;P=self.P;S=self.stations;fs=self.fs;self.pumps=[]
        if c.get('isolation_db',300)<150 and c.get('cancel_leak',True):
            w=w.astype(complex)-np.diag(self.leakage())
        mid=self.grid.mean();delta=.001*c.get('spacing_ghz',25.)
        walk=delta*((self.freq_input-mid)*c.get('walk_ps',0.)+(self.freq_output-mid)*(c.get('walk_ps',0.)-c.get('idler_walk_ps',0.)))
        self.pm=np.sinc(walk)
        walk_s=c.get('walk_ps',0.);walk_i=c.get('idler_walk_ps',0.)
        self.site_mid=(8*np.arange(P)+3.5) if self.coarse_case and not(c.get('star_output',False) and c.get('star_qpm','common')=='common') else np.full(P,mid)
        def susceptibility(rr,cc,sites):
            return np.sinc(delta*((self.grid[cc]-mid)*walk_s+(self.grid[rr]-self.site_mid[sites])*(walk_s-walk_i)))
        if self.coarse_case:
            rr,cc=np.indices(w.shape);self.pm=susceptibility(rr,cc,self.color[rr])

        # Static, centered first-order PM: an inverse mask and energy sensitivity.
        # A distributed split-step option below simulates the corresponding propagation.
        if np.min(abs(self.pm))<1e-6: raise ValueError('Near-zero transfer requires a discarded operating point')
        extra=c.get('extra_pump_bins',None)
        if extra is not None:
            if not self.coarse_case:raise ValueError('Full-frequency cooperative program uses coarse output')
            raw=np.zeros((P,self.outputs,fs),complex)
            input_n=np.arange(self.n);biggest=2*int(self.grid[-1])
            fine=self.si[:,self.grid*self.span]
            self.program_power=0.
            compensate=c.get('edge_comp',0.)
            spectrum=None
            if compensate:
                u=np.arange(fs)/fs
                threshold=(self.R-1)/(self.R*8)
                gate=np.pi/4*(1-.5*(1+np.tanh((u-threshold)/max(.002,c.get('edge_ps',1.5)*c.get('spacing_ghz',25.)/1000))))
                boost=1+compensate*(1/np.cos(gate)-1)
                spectrum=np.fft.fft(boost)/fs
            for q in range(biggest+1):
                oo=q-self.grid;inside=(oo>=0)&(oo<self.n)
                target=np.zeros(self.n,complex);target[inside]=w[oo[inside],input_n[inside]]
                if spectrum is not None:target=np.sum(spectrum[(oo[:,None]-self.grid[None,:])%fs]*w.T,axis=1)
                aa,bb=np.indices((P,self.outputs));aa=aa.ravel();bb=bb.ravel()
                low=8*bb+aa
                allowed=(q>=low-extra)&(q<=low+63+extra)
                aa=aa[allowed];bb=bb[allowed]
                H=fine[aa].conj().T*self.ro[bb[:,None],(oo[None,:]*self.span)%self.ns].T
                H*=np.sinc(delta*((self.grid[:,None]-mid)*walk_s+(oo[:,None]-self.site_mid[bb][None,:])*(walk_s-walk_i)))
                if c.get('ridge',0)>0:
                    # The single physical analog band selector rejects most
                    # distant raw idlers. Price its residual in the compiler.
                    distance=np.maximum(0,np.maximum(-oo,oo-(self.n-1)))
                    penalty=1/np.sqrt(1+(distance/max(.1,c.get('outer_bins',4)))**2)
                    A=penalty[:,None]*H
                    coef=np.linalg.solve(A.conj().T@A+c['ridge']*np.eye(len(aa)),A.conj().T@(penalty*target))
                elif len(aa)==self.n:
                    coef=np.linalg.solve(H,target)
                else:
                    # First match every native row. Use spare pump coordinates
                    # to minimize field energy at the remaining raw frequencies.
                    A=H[inside];f=target[inside];u,z,vh=np.linalg.svd(A,full_matrices=True)
                    rank=int(np.sum(z>1e-9))
                    coef=vh[:rank].conj().T@((u[:,:rank].conj().T@f)/z[:rank])
                    null=vh[rank:].conj().T
                    if null.shape[1] and np.any(~inside):
                        coef+=null@np.linalg.lstsq(H[~inside]@null,-H[~inside]@coef,rcond=1e-7)[0]
                raw[aa,bb,q]=coef
            self.program_power=float(np.sum(abs(raw)**2))
            for t in range(S):
                coeff=np.zeros((P,fs),complex)
                for site in range(P):
                    a=(site-t)%S
                    trans=self.port**2*self.ds**t*self.di**(S-1-t)
                    coeff[site]=raw[a,site]/(np.sqrt(self.gain)*trans*self.wrap_amp)
                    if c.get('ingress_delays',False):
                        coeff[site]*=np.exp(-2j*np.pi*np.arange(fs)*self.delays[site])
                self.pumps.append(np.tile(np.fft.ifft(coeff,axis=-1)*fs,(1,self.span))*self.pumpwin)
            if c.get('fit_guard',False):
                from guard_compile import equalize
                equalize(self)
            return
        if c.get('calibrate',False):
            # At each physical pump frequency all pump addresses have a square
            # transfer into the native (output,input) entries sharing that sum.
            # Calibrate once per fabricated pair of router responses.
            clean=np.empty(w.shape,complex)
            rank=np.add.outer(self.grid,self.grid);fine=self.si[:,self.grid*self.span];out=self.ro[:,self.grid*self.span]
            for q in np.unique(rank):
                rr,cc=np.where(rank==q);aa=self.grid[cc]%P;bb=self.color[rr]
                H=fine[aa[None,:],cc[:,None]].conj()*out[bb[None,:],rr[:,None]]
                # nominal program uses fin / fout per coefficient. PM is attached
                # to the actual interacting pair, independent of its route at a
                # common physical frequency and common guide design.
                H*= (self.fin[cc]/self.fout[rr])[None,:]
                if np.linalg.cond(H)>1e4: raise ValueError('Router calibration is ill-conditioned')
                # Each coarse-output guide has its own fixed QPM center.
                sites=(bb if self.rot=='signal' else aa)[None,:]
                H*=susceptibility(rr[:,None],cc[:,None],sites)
                clean[rr,cc]=np.linalg.solve(H,w[rr,cc])
            prog=clean
        else:
            prog=w/self.pm if c.get('inverse_pm',True) else w
        for t in range(S):
            coeff=np.zeros((P,fs),complex)
            for site in range(P):
                a=site if self.rot=='idler' else (site-t)%S
                b=(site-t)%S if self.rot=='idler' else site
                if a>=P or b>=self.outputs:continue
                cols=self.sgroups[a];rows=self.igroups[b];ix=np.ix_(rows,cols)
                qs=self.grid[rows,None]+self.grid[None,cols]
                assert len(np.unique(qs))==qs.size
                trans=self.port**2*self.ds**t*self.di**(S-1-t)
                block=prog[ix]*self.fin[None,cols]/self.fout[rows,None]
                coeff[site,qs]=block/(np.sqrt(self.gain)*trans*self.wrap_amp)
            self.pumps.append(np.tile(np.fft.ifft(coeff,axis=-1)*fs,(1,self.span))*self.pumpwin)

    def one_mix(self,s,i,p):
        c=self.cfg
        if not c.get('distributed',False):
            propagate(s.size,s,i,p,self.steps);return
        # Strang split in the native signal retarded frame with mismatches around
        # independently centered carriers. Common walk-off phases deembedded.
        nstep=c.get('slices',4);delta=.001*c.get('spacing_ghz',25.);mid=self.grid.mean()
        mid_i=self.site_mid[:,None]
        ip=np.exp(-1j*np.pi*(self.f-mid_i)*delta*c.get('idler_walk_ps',0.)/nstep)
        pp=np.exp(-1j*np.pi*(self.f-mid-mid_i)*delta*c.get('walk_ps',0.)/nstep)
        # Deembed the central shift at both boundaries: equivalently place
        # unshifted field reference planes at z=L/2.
        def shift(a,z):return np.fft.ifft(np.fft.fft(a,axis=-1)*z,axis=-1)
        i[:]=shift(i,ip**(-nstep));p[:]=shift(p,pp**(-nstep))
        for j in range(nstep):
            i[:]=shift(i,ip);p[:]=shift(p,pp)
            s/=nstep;i/=nstep;p/=nstep
            propagate(s.size,s,i,p,1)
            s*=nstep;i*=nstep;p*=nstep
            i[:]=shift(i,ip);p[:]=shift(p,pp)
        i[:]=shift(i,ip**(-nstep));p[:]=shift(p,pp**(-nstep))

    def flow(self,field,rng,*,training=False,dynamic=True,return_data=None):
        c=self.cfg;P=self.P;S=self.stations;v=len(field);sl=self.sl;idx=self.idx;ns=self.ns
        delayed=c.get('ingress_delays',False)
        if delayed:
            # Actual two-window splice and causal eight-arm FIR. Receive a
            # slightly extended input interval so each guide sees its own
            # phase-delayed signal over the same single-period pump aperture.
            T=1000/c.get('spacing_ghz',25.);edge=c.get('edge_ps',1.5)/T
            nt=self.fs;ph=np.arange(nt)/nt;start=self.pad*nt
            duplicated=np.zeros((v,ns),complex);payload=field[:,sl]
            duplicated[:,start-nt:start]=payload*np.cos(rotation(ph-1,edge))/np.sqrt(2)
            duplicated[:,start:start+nt]=payload*np.sin(rotation(ph,edge))/np.sqrt(2)
            paths=np.stack([np.roll(duplicated,m*nt//P,axis=-1) for m in range(P)],axis=1)
            if self.partial==P:
                incoming=np.einsum('am,bmt->bat',self.imix@self.wi.weights,paths,optimize=True)
            else:
                g=self.partial;h=P//g
                Wg=np.exp(2j*np.pi*np.outer(np.arange(g),np.arange(g))/g)/g
                group=np.einsum('am,bmt->bat',self.partial_mix@Wg,paths[:,::h],optimize=True)
                incoming=np.stack([np.roll(group[:,p%g],(p//g)*nt//P,axis=-1) for p in range(P)],axis=1)/np.sqrt(h)
            s=np.zeros((v,S,ns),complex)
            for site,delay in enumerate(self.delays):
                s[:,site]=np.roll(incoming[:,site],round((delay+self.clock_shift)*nt),axis=-1)
                if c.get('capture_gate',False):
                    u=self.u-delay
                    s[:,site]*=np.sin(rotation(u+self.delays[-1],edge))*np.cos(rotation(u-1,edge))
            # Wider diagnostic capture used in early comparisons.
            if not c.get('capture_gate',False):s*=((self.u>=-.27)&(self.u<1.27))
            s*=self.port*self.norm
        elif self.real_ports:
            s=np.zeros((v,S,ns),complex)
            s[:,:P,sl]=self.wi.input(field[:,sl],self.imix)*self.port*self.norm
        elif c.get('cyclic',True):
            # Linear tap support <T: a duplicated input and a two-window output fold implement cyclic routing.
            sig=np.fft.ifft(np.fft.fft(field[:,sl],axis=-1)[:,None,:]*self.si[:,idx],axis=-1)
            s=np.zeros((v,S,ns),complex);s[:,:P,sl]=sig*self.port*self.norm/np.sqrt(c.get('input_copies',2))
        else:
            s=np.zeros((v,S,ns),complex);s[:,:P]=np.fft.ifft(np.fft.fft(field,axis=-1)[:,None,:]*self.si,axis=-1)*self.port*self.norm
        wigner=c.get('vac_rep')=='symmetric'
        def vac():return self.norm*np.sqrt(self.L*self.fs/((4 if wigner else 2)*self.bright))*(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))
        if c.get('vacuum',True) and dynamic:s+=vac()
        i=(vac() if wigner and dynamic else np.zeros_like(s))
        if dynamic and c.get('exchange_db',300)<150 and getattr(self,'carry',None) is not None:
            eps=10**(-c['exchange_db']*c.get('clear_encounters',1)/20)
            s+=eps*self.carry[0];i+=eps*self.carry[1]
        ret=[];e_inc=e_res=e_drive=0.
        for t,mask in enumerate(self.pumps):
            base=mask if return_data is None else mask-self.u_ret*self.r_ret*self.mean[t]
            drive=base if c['reads']==1 else base/math.sqrt(1-self.u_ret**2)
            p=np.broadcast_to(mask,(v,P,ns)).copy() if return_data is None else self.u_ret*self.r_ret*return_data[t]*jitter((v,P,1),rng,c.get('ret_jitter',.01))+base
            e_drive+=np.sum(abs(drive)**2)/self.fs;e_inc+=np.sum(abs(p)**2)/(v*self.fs)
            # Include every generated temporal mode in both registers on the following lap.
            slive=np.ascontiguousarray(s[:,:P]);ilive=np.ascontiguousarray(i[:,:P]);p=np.ascontiguousarray(p)
            if c.get('isolation_db',300)<150:
                slive,ilive=self.facet(slive,ilive,False)
                slive=np.ascontiguousarray(slive);ilive=np.ascontiguousarray(ilive)
                self.one_mix(slive,ilive,p)
                slive,ilive=self.facet(slive,ilive,True,rng if dynamic else None)
            else:self.one_mix(slive,ilive,p)
            s[:,:P]=slive;i[:,:P]=ilive
            e_res+=np.sum(abs(p)**2)/(v*self.fs);ret.append(p.mean(axis=0) if training else p)
            if t<S-1:
                if self.rot=='idler':i=np.roll(i,1,axis=1)
                else:
                    s=np.roll(s,1,axis=1)
                    if delayed:
                        offsets=np.rint((self.delays-np.roll(self.delays,1))*self.fs).astype(int)
                        for site,off in enumerate(offsets):s[:,site]=np.roll(s[:,site],off,axis=-1)
                s*=self.ds;i*=self.di
                if dynamic:
                    if c.get('delay_jitter_fs',0)>0:
                        scale=c['delay_jitter_fs']*c.get('spacing_ghz',25.)*1e-6
                        omega=-2j*np.pi*(self.f-self.grid.mean())
                        def clock_noise(z):
                            phase=rng.normal(0,scale,size=(v,S,1))*omega
                            return np.fft.ifft(np.fft.fft(z,axis=-1)*np.exp(phase),axis=-1)
                        s=clock_noise(s);i=clock_noise(i)
                    s*=jitter((v,S,1),rng,c.get('lap_jitter',.006));i*=jitter((v,S,1),rng,c.get('lap_jitter',.006))
                    if c.get('vacuum',True):s+=math.sqrt(1-self.ds**2)*vac()
                    if wigner:i+=math.sqrt(1-self.di**2)*vac()
        if self.rot=='idler':i=np.roll(i,1,axis=1)
        if dynamic and c.get('exchange_db',300)<150:
            if self.rot=='signal':
                sf=np.roll(s,1,axis=1)
                if delayed:
                    for a,d in enumerate(self.delays-np.roll(self.delays,1)):sf[:,a]=np.roll(sf[:,a],round(d*self.fs),axis=-1)
            else:sf=s.copy()
            self.carry=(sf*jitter((v,S,1),rng,.03),i*jitter((v,S,1),rng,.03))
        if delayed:
            # Broadband balanced star, with the 1/sqrt(8) field transfer
            # included once. Optical shutters clear blank intervals.
            y=i.sum(axis=1)*self.port/(self.norm*np.sqrt(P))
            y[:,~self.window]=0.
        elif self.real_ports:
            src=np.zeros((v,self.R,self.fs),complex);src[:,:self.outputs]=i[:,:self.outputs,sl]
            y=np.zeros((v,ns),complex);y[:,sl]=self.wo.output(src,self.omix)*self.port/self.norm
        elif c.get('cyclic',True):
            yf=(np.fft.fft(i[:,:self.outputs,sl],axis=-1)*self.ro[:,idx]).sum(axis=1)
            y=np.zeros((v,ns),complex);y[:,sl]=np.fft.ifft(yf,axis=-1)*self.port/self.norm/np.sqrt(c.get('output_folds',2))
        else:
            y=np.fft.ifft((np.fft.fft(i[:,:self.outputs],axis=-1)*self.ro).sum(axis=1),axis=-1)*self.port/self.norm
        if wigner and dynamic:
            # Symmetric vacuum through the final passive transmission.
            y+=np.sqrt((1-self.port**2)*self.L*self.fs/(4*self.bright))*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))
        return y,ret,dict(pump_pj=float(e_drive/self.slope/.25/self.speed),depletion=float((e_inc-e_res)/max(e_inc,1e-20)))

if __name__=='__main__':
    import argparse,json
    from packet import run
    p=argparse.ArgumentParser();p.add_argument('config');a=p.parse_args()
    print(json.dumps(run(json.loads(a.config),CRT),indent=1))
