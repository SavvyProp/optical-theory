"""Independent stationary dual-mode rings and external passive bank fanout.

H inputs and H outputs, F native frequencies per port. Each input/output bank
pair has L local guides and V=F/L visits. Both fields stay in the same physical
guide through the entire train. Their relative delay is T/F per visit. The only
spatial fanout/combiner is at the two exterior boundaries.
"""
import numpy as np
from scipy.linalg import lu_factor,lu_solve
from wrappers import rotation
from native_window import envelope
from walk_program import Emission

class StaticBlock:
    def __init__(self,op,bi,bo):
        L,V,h,F,g=op.L,op.passes,op.h,op.f,op.g;self.op=op
        t,a=np.indices((V,L));self.visit=t.ravel();self.a=a.ravel();self.site=(bo*h+bi)*L+self.a
        self.remaining=V-1-self.visit+int(op.final_return)
        self.ids=self.remaining*op.known_i[self.site]-op.out_align[self.site]
        err=self.visit*op.known_s[self.site]+self.ids
        self.base=self.visit/op.walk_den+err
        self.path=self.base[None,:]+op.uclock+self.a[None,:]//g/L+np.arange(g)[:,None]/g
        ft=op.mix[bi]@np.exp(2j*np.pi*np.outer(np.arange(g),np.arange(g))/g)/g
        power=op.ds**self.visit*op.di**(V-1-self.visit)*op.last_di
        weights=ft[self.a%g].T.conj()[:,None,:]*op.star_phase[bo,bi*L+self.a][None,None,:]
        weights*=np.sqrt(1-op.terminal_eps**2)/np.sqrt(h*L/g*op.m)
        self.coeff=weights*power[None,None,:]*np.exp(2j*np.pi*(op.grid[None,:,None]*self.path[:,None,:]-(F-1)/2*err[None,None,:]))
        self.A=self.coeff.sum(axis=0)
        gate=op.c['edge_ps']*op.c['pitch']/1000
        dif=op.samp[:,None,None]-self.path[None,:,:];self.gate=np.where(dif<0,np.cos(rotation(dif,gate)),np.sin(rotation(dif,gate)))
        clock=op.samp[:,None]-self.base[None,:]
        capture=(np.sin(rotation(clock+op.span_delay,gate))*np.cos(rotation(clock-1,gate)))
        if op.contra and op.c.get('physical_duplex_aperture'):capture=op.contra.aperture(clock,-op.span_delay,1.,self.site)
        self.gate*=capture[:,None,:]
        if op.c.get('native_window_ps',0.)>0:self.gate*=envelope(dif+.5/op.FS,op.c)
        self.cache=[]
        if op.c['fit_steps'] and op.FS*F*F<=18_000_000:
            for start in range(0,op.FS,32):
                cut=slice(start,start+32);self.cache.append((cut,self.batch(cut).astype(np.complex64)))
    def batch(self,cut):return np.einsum('kfc,tkc->tfc',self.coeff,self.gate[cut],optimize=True)
    def apply(self,x,back=False):
        op=self.op;y=np.zeros((op.FS,len(self.visit) if back else op.f),complex)
        for cut,z in (self.cache or [(slice(j,j+32),None) for j in range(0,op.FS,32)]):
            if z is None:z=self.batch(cut)
            y[cut]=np.einsum('tfc,tf->tc',z.conj(),x[cut],optimize=True) if back else np.einsum('tfc,tc->tf',z,x[cut],optimize=True)
        return y

def zero_pump(op,bi,bo):
    F,L,V,g=op.f,op.L,op.passes,op.g;z=op.grid;l=np.arange(L);mid=(F-1)/2
    sites=(bo*op.h+bi)*L+l;ft=op.mix[bi]@np.exp(2j*np.pi*np.outer(np.arange(g),np.arange(g))/g)/g
    s=np.zeros((L,F),complex)
    for a in l:s[a]=ft[a%g]@np.exp(-2j*np.pi*(np.arange(g)[:,None]/g+op.uclock+(a//g)/L)*z)/np.sqrt(op.h*L/g)
    i=np.zeros_like(s);c=op.c;eps=10**(-c['isolation_db']/20);aa=np.sqrt(1-eps**2);p1=eps*op.static_facet[sites,None];p2=-p1*np.exp(1j*c['facet_offset'])
    si=op.ds*np.exp(-2j*np.pi*(z/op.walk_den+(z-mid)*op.known_s[sites,None])-1j*op.return_curvature(z,True)[sites])
    ii=op.di*np.exp(-2j*np.pi*(z-mid)*op.known_i[sites,None]-1j*op.return_curvature(z,False)[sites])
    for t in range(V):
        s,i=aa*s-p1.conj()*i,p1*s+aa*i;s,i=aa*s-p2.conj()*i,p2*s+aa*i
        if t<V-1:s*=si;i*=ii
    if op.final_return:
        s*=si*op.last_ds/op.ds;i*=ii*op.last_di/op.di
    read=np.sqrt(1-op.terminal_eps**2)*i+op.terminal_eps*op.terminal_phase[sites,None]*s
    read*=np.exp(2j*np.pi*(z-mid)*op.out_align[sites,None])
    return (op.star_phase[bo,bi*L+l]@read)*op.out_native_h*op.port**2*np.sqrt(op.gain/(2*op.m))

def compile_stationary(op,w):
    h,F,V,S,fs,c=op.h,op.f,op.passes,op.sites,op.FS,op.c;z=op.grid;mid=(F-1)/2;u=op.pump_u;keep=u%fs
    outside=~np.isin(np.arange(fs),keep);r=u[:,None]-z;valid=(r>=0)&(r<F);rr=r.clip(0,F-1)
    surf=np.sinc(.001*c['pitch']*((z[None,:]-mid)*c['walk_ps']+(rr-mid)*(c['walk_ps']-c['idler_walk_ps'])))
    if np.min(abs(surf[valid]))<.01:raise ValueError('Native phase matching is too close to zero.')
    op.pumps=np.zeros((V,S,op.ns),complex);op.walk_audit=[];op.fit_history=[];power=0.
    def project(x):
        xp=np.fft.fft(x,axis=0);xp[outside]=0;return np.fft.ifft(xp,axis=0)
    for bo in range(h):
        for bi in range(h):
            block=StaticBlock(op,bi,bo);wloc=np.array(w[bo*F:(bo+1)*F,bi*F:(bi+1)*F],dtype=complex)
            if c['isolation_db']<150 or op.terminal_eps>1e-7:wloc[z,z]-=zero_pump(op,bi,bo)
            target=np.where(valid,wloc[rr,z]*op.chirp[rr]*op.chirp[None,:]/(surf*op.out_native_h[rr]),0.)
            A=block.A;sv=np.linalg.svd(A,compute_uv=False);cond=float(sv[0]/max(1e-18,sv[-1]))
            if cond>1e5:raise ValueError('Stationary group delay causes an ill-conditioned dense map.')
            coords=A.shape[1];square=coords==F
            def inverse(mat,rhs):
                return np.linalg.solve(mat,rhs) if square else np.linalg.lstsq(mat,rhs,rcond=c.get('redundant_rcond',1e-10))[0]
            coeff=np.zeros((fs,coords),complex);coeff[keep]=inverse(A,target.T).T
            resid=float(np.linalg.norm(coeff[keep]@A.T-target)/max(1e-20,np.linalg.norm(target)))
            time=np.fft.ifft(coeff,axis=0)*fs;prior=time.copy();fit=None
            if c['fit_steps']:
                em=Emission(op) if c.get('fit_terminal') else None
                goal=em.target(wloc) if em else time@A.T
                forward=lambda v:em.forward(block.apply(v)) if em else block.apply(v)
                back=lambda v:block.apply(em.backward(v) if em else v,True)
                reg=c['fit_reg'];res=goal-forward(time);grad=project(back(res));direct=grad.copy();gn=np.vdot(grad,grad).real
                for _ in range(c['fit_steps']):
                    delta=forward(direct);dd=np.vdot(delta,delta).real+reg*np.vdot(direct,direct).real
                    if dd<1e-20:break
                    alpha=gn/dd;time+=alpha*direct;res-=alpha*delta;grad=project(back(res)-reg*(time-prior));gn2=np.vdot(grad,grad).real
                    direct=grad+(gn2/max(1e-20,gn))*direct;gn=gn2
                fit=float(np.linalg.norm(res)/max(1e-20,np.linalg.norm(goal)))
            physical=np.fft.fft(time,axis=0)/fs
            if op.has_curve:
                sg=np.exp(1j*op.return_curvature(z,True)[block.site].T*block.visit)
                for iq,k in enumerate(keep):
                    B=A*sg*np.exp(-1j*op.return_curvature(r[iq],False)[block.site].T*block.remaining)
                    if iq in (0,len(u)//4,len(u)//2,3*len(u)//4,len(u)-1):
                        s=np.linalg.svd(B,compute_uv=False);cond=max(cond,float(s[0]/max(s[-1],1e-18)))
                    physical[k]=inverse(B,A@physical[k])
                if cond>1e5:raise ValueError('Stationary dispersive map is ill-conditioned.')
            physical[keep]*=np.exp(2j*np.pi*(u[:,None]-(F-1))*block.ids[None,:])
            time=np.fft.ifft(physical,axis=0)*fs*np.sqrt(2)/(np.sqrt(op.gain)*op.port**2)
            op.pumps[block.visit,block.site,op.sl]=time.T
            val=float(np.linalg.norm(time)**2/fs);power+=val;op.fit_history.append(fit)
            op.walk_audit.append(dict(input_bank=bi,output_bank=bo,all_basis_and_exterior_residual=resid,condition=cond,finite_pump_power=val))
    op.total_launch_optical_pj=power/op.slope
