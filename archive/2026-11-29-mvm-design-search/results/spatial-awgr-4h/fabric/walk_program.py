"""Native multi-bus Fourier/Hankel compiler with one passive delay T/N per signal hop.

The spatial ring is ordered by residue q, then bank h. All h buses carry the
same complete F=m²d frequencies. Each output bank's m guides meet each input
residue d times. For fixed bank pair and residue, t/H enumerates a constant
plus every Fourier index modulo md. The input-period guard is strictly <T/m.
"""
from math import sqrt
import numpy as np
from wrappers import rotation


class Block:
    def __init__(self,op,bi,bo):
        self.op=op;h,m,F,d,S=op.h,op.m,op.f,op.tours,op.sites;g=op.g
        q,a,ell=np.indices((m,m,d));self.q=q.ravel();self.a=a.ravel();self.ell=ell.ravel()
        self.acc=op.station(bo,self.q);self.source=op.station(bi,self.a)
        self.visit=op.first_meet[self.acc,self.source]+self.ell*S
        self.site=op.s_path[self.visit,self.source]
        self.offset=self.visit/op.n
        hops=np.arange(1,op.passes+1)[:,None]
        hop_indices=op.s_path[hops,self.source[None,:]]
        take=np.arange(op.passes)[:,None]<self.visit[None,:]
        self.signal_error=np.sum(op.known_s[hop_indices]*take,axis=0)
        ihops=op.i_path[(self.visit[None,:]+hops).clip(0,op.passes),self.acc[None,:]]
        self.idler_error=np.sum(op.known_i[ihops]*(hops<op.passes-self.visit[None,:]),axis=0)
        err=self.signal_error+self.idler_error
        self.trans=op.ds**self.visit*op.di**(op.passes-1-self.visit)
        fine=op.mix[bi]@(np.exp(2j*np.pi*np.outer(np.arange(g),np.arange(g))/g)/g)
        self.delays=self.offset[None,:]+op.uclock+np.arange(g)[:,None]/g+(self.a//g)[None,:]/m+err[None,:]
        # C[k, input f, physical pump slot] includes the Fourier arm, clock
        # phase, actual path transfer and passive 1/sqrt(m) star amplitude.
        ray=np.exp(2j*np.pi*op.grid[None,:,None]*self.delays[:,None,:])
        spatial=fine[self.a%g,:].conj().T[:,None,:]/np.sqrt(m//g)/np.sqrt(m)
        self.coeff=ray*spatial*(op.star_phase[bo,self.q]*self.trans*np.exp(-2j*np.pi*err*(F-1)/2))[None,None,:]
        self.linear=self.coeff.sum(axis=0)
        self.conjugate=False
        edge=op.c['edge_ps']*op.c['pitch']/1000
        wave=op.samp[:,None,None]-self.delays[None,:,:]
        self.gate=np.where(wave<0,np.cos(rotation(wave,edge)),np.sin(rotation(wave,edge)))
        gp=op.samp[:,None]-self.offset[None,:]-err[None,:]
        self.gate*= (np.sin(rotation(gp+op.span_delay,edge))*np.cos(rotation(gp-1,edge)))[:,None,:]
        self.chunks=[]
        # Cache in complex64 when a large all-basis table would otherwise be
        # repeatedly rebuilt in each calibrated mask iteration.
        if op.c.get('fit_steps',0) and op.c.get('cache_basis',True) and self.op.FS*self.op.f**2<=17_000_000:
            for j in range(0,self.op.FS,32):
                ix=slice(j,min(self.op.FS,j+32));self.chunks.append((ix,self.batch(ix).astype(np.complex64)))

    def batch(self,ix):return np.einsum('kfc,tkc->tfc',self.coeff,self.gate[ix],optimize=True)

    def apply(self,x,backward=False):
        y=np.zeros_like(x)
        batches=self.chunks if self.chunks else ((slice(j,min(self.op.FS,j+32)),None) for j in range(0,self.op.FS,32))
        for ix,z in batches:
            if z is None:z=self.batch(ix)
            y[ix]=(np.einsum('tfc,tf->tc',z.conj(),x[ix],optimize=True) if backward else np.einsum('tfc,tc->tf',z,x[ix],optimize=True))
        return y


def bleed(op):
    c=op.c;m,F,h,S=op.m,op.f,op.h,op.sites;g=op.g;z=op.grid
    eps=10**(-c['isolation_db']/20);diag=np.sqrt(1-eps**2)
    z1=eps*op.static_facet[:,None];z2=-z1*np.exp(1j*c['facet_offset'])
    out=np.zeros((h,h,F),complex)
    for bi in range(h):
        a=np.arange(m);fine=op.mix[bi]@(np.exp(2j*np.pi*np.outer(np.arange(g),np.arange(g))/g)/g)
        had=fine[a%g]@np.exp(-2j*np.pi*np.arange(g)[:,None]*z[None,:]/g)
        had*=np.exp(-2j*np.pi*(op.uclock+(a//g)/m)[:,None]*z[None,:])/np.sqrt(m//g)
        s=np.zeros((S,F),complex);s[op.station(bi,a)]=had;i=np.zeros_like(s)
        for t in range(op.passes):
            s,i=diag*s-z1.conj()*i,z1*s+diag*i;s,i=diag*s-z2.conj()*i,z2*s+diag*i
            if t<op.passes-1:
                s,i=(q[0] for q in op.route(s[None],i[None]))
                s*=np.exp(-2j*np.pi*(z/op.n+(z-(F-1)/2)*op.known_s[:,None]))*op.ds
                i*=op.di*np.exp(-2j*np.pi*(z-(F-1)/2)*op.known_i[:,None])
        i=np.sqrt(1-op.terminal_eps**2)*i+op.terminal_eps*op.terminal_phase[:,None]*s
        b=i[op.final_sites].reshape(m,h,F).transpose(1,0,2)
        out[:,bi]=np.einsum('hq,hqf->hf',op.star_phase,b)*op.port**2*np.sqrt(op.gain)/(np.sqrt(2*m))*op.out_native_h
    return out


class Emission:
    """Finite desired-packet/analogue-filter adjoints for one independently set bus block."""
    def __init__(self,op):
        self.op=op;self.car=np.exp(-2j*np.pi*op.samp[:,None]*op.grid[None,:])
        c=op.c;mid=(op.f-1)/2
        pm=np.sinc(.001*c['pitch']*((op.grid[None,:]-mid)*c['walk_ps']+(op.freq[:,None]-mid)*(c['walk_ps']-c['idler_walk_ps'])))
        self.h=op.out_h[:,None]*pm
        edge=c['output_shutter_ps']*c['pitch']/1000;t=(np.arange(op.FS)+.5)/op.FS
        self.win=((np.sin(np.pi/2*np.minimum(1,np.minimum(t,1-t)/edge)) if edge else np.ones(op.FS))*op.native_gate)[:,None]

    def passband(self,x,back):
        op=self.op;ext=np.zeros((op.ns,op.f),complex);ext[op.sl]=x
        return np.fft.ifft(np.fft.fft(ext,axis=0)*(self.h.conj() if back else self.h),axis=0)[op.sl]

    def forward(self,x):return self.win*self.passband(self.car*x,False)
    def backward(self,x):return self.car.conj()*self.passband(x*self.win,True)

    def target(self,matrix):
        op=self.op;coeff=np.zeros((op.FS,op.f),complex)
        coeff[:op.f]=matrix*op.chirp[:,None]*op.chirp[None,:]
        return np.fft.ifft(coeff,axis=0)*op.FS*op.native_win[:,None]


def compile_walk(op,w):
    h,m,F,S,fs,c=op.h,op.m,op.f,op.sites,op.FS,op.c
    wt=w.reshape(h,F,h,F).transpose(0,2,1,3).astype(complex).copy()
    if c['isolation_db']<150 or op.terminal_eps>1e-7:
        le=bleed(op)
        for bo in range(h):
            for bi in range(h):wt[bo,bi,np.arange(F),np.arange(F)]-=le[bo,bi]
    addr=op.pump_u;keep=addr%fs;outside=~np.isin(np.arange(fs),keep);r=addr[:,None]-op.grid;valid=(r>=0)&(r<F);rr=r.clip(0,F-1)
    pm=np.sinc(.001*c['pitch']*((op.grid[None,:]-(F-1)/2)*c['walk_ps']+(rr-(F-1)/2)*(c['walk_ps']-c['idler_walk_ps'])))
    if np.min(abs(pm[valid]))<.01:raise ValueError('Native phase matching has near-zero transfer within the required dense map.')
    op.pumps=np.zeros((op.passes,S,op.ns),complex);op.fit_history=[];op.walk_audit=[];norm=0.;reg=c['fit_reg']
    def project(x):
        z=np.fft.fft(x,axis=0);z[outside]=0.;return np.fft.ifft(z,axis=0)
    for bo in range(h):
        for bi in range(h):
            block=Block(op,bi,bo);goal=np.where(valid,wt[bo,bi,rr,op.grid]*op.chirp[rr]*op.chirp[None,:]/(pm*op.out_native_h[rr]),0.)
            A=block.linear;sv=np.linalg.svd(A,compute_uv=False);cond=float(sv[0]/sv[-1]);
            if cond>1e5:raise ValueError('Physically programmed block is ill-conditioned.')
            coeff=np.zeros((fs,F),complex);coeff[keep]=np.linalg.solve(A,goal.T).T
            err=float(np.linalg.norm(A@coeff[keep].T-goal.T)/max(1e-20,np.linalg.norm(goal)))
            time=np.fft.ifft(coeff,axis=0)*fs;old=time.copy()
            emission=Emission(op) if c.get('fit_terminal') else None
            target=emission.target(wt[bo,bi]) if emission else time@A.T
            if c['fit_steps']:
                def forward(wave):
                    z=block.apply(wave);return emission.forward(z) if emission else z
                def backward(wave):
                    return block.apply(emission.backward(wave) if emission else wave,True)
                resid=target-forward(time);gradient=project(backward(resid));direction=gradient.copy();gn=float(np.vdot(gradient,gradient).real)
                for it in range(c['fit_steps']):
                    fd=forward(direction);den=np.vdot(fd,fd).real+reg*np.vdot(direction,direction).real
                    if den<1e-22:break
                    alpha=gn/den;time+=alpha*direction;resid-=alpha*fd
                    grad=project(backward(resid)-reg*(time-old));newgn=float(np.vdot(grad,grad).real)
                    direction=grad+(newgn/max(gn,1e-22))*direction;gn=newgn
                fit=float(np.linalg.norm(resid)/max(1e-20,np.linalg.norm(target)))
            else:fit=None
            op.fit_history.append(fit);op.walk_audit.append(dict(input_bank=bi,output_bank=bo,all_basis_and_exterior_residual=err,condition=cond,
                    static_pump_power=float(np.linalg.norm(old)**2/fs),finite_pump_power=float(np.linalg.norm(time)**2/fs)))
            if np.any(block.idler_error):
                # Undo the subsequent stationary idler delay on each programmed
                # pump tone. The remaining source-dependent slope is in B.
                raw=np.fft.fft(time,axis=0)
                freqs=np.fft.fftfreq(fs)*fs
                raw*=np.exp(2j*np.pi*(freqs[:,None]-(F-1))*block.idler_error[None,:])
                time=np.fft.ifft(raw,axis=0)
            time*=np.sqrt(2)/(np.sqrt(op.gain)*op.port**2)
            op.pumps[block.visit,block.site,op.sl]=time.T
            norm+=float(np.linalg.norm(time)**2/fs)
    op.total_launch_optical_pj=norm/op.slope
