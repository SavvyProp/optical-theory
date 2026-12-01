"""One passive mode-selective pair coupler per working-rail transit.

Each site has two returning low-frequency modes. In the conditional junction,
S crosses to C(s)=-1-s and I takes the bar path. The common dual-mode waveguide
wiring applies R(s)=-s. S then advances by 1 and I reflects each visit.
The complex unitary for each mode is applied at the electric-field level.
"""
import numpy as np
from scipy.linalg import lu_factor,lu_solve
from walk_program import bleed

class ConditionalSwap:
    def __init__(self,op,seed):
        S=op.sites;site=np.arange(S);self.op=op;c=op.c
        self.partner=np.asarray(c.get('junction_partner',(-1-site)%S),int)
        self.wire=np.argsort(np.asarray(c.get('common_wiring_post',(-site)%S),int))
        rng=np.random.default_rng(seed);idx=np.minimum(site,self.partner)
        # Both ports of each reciprocal 2x2 junction have the same unitary
        # coupling angle. Static disorder is shared across repeated visits.
        pair=rng.normal(0,c.get('junction_angle_sigma',0.),S)[idx]
        self.epss=np.sin(np.arcsin(10**(-c.get('junction_er_s_db',300.)/20))+pair)
        self.epsi=np.sin(np.arcsin(10**(-c.get('junction_er_i_db',300.)/20))+pair)
        self.a=np.sqrt(1-self.epss**2);self.b=np.sqrt(1-self.epsi**2)
        self.Es=np.diag(-1j*self.epss)+np.diag(self.a)@np.eye(S)[self.partner]
        self.Ei=np.diag(self.b)+np.diag(1j*self.epsi)@np.eye(S)[self.partner]
        style=c.get('junction_phase_style','zero')
        if style=='zero':ps=pi=np.zeros(S)
        elif style=='specified':
            ps=np.asarray(c['junction_static_s']);pi=np.asarray(c['junction_static_i'])
            if ps.shape!=(S,) or pi.shape!=(S,):raise ValueError('Wrong count of static modal phase settings.')
        else:
            prng=np.random.default_rng(c.get('junction_phase_seed',311))
            ps=prng.uniform(-np.pi,np.pi,S)
            if style=='common':pi=ps
            elif style=='dual':pi=prng.uniform(-np.pi,np.pi,S)
            elif style=='opposite':pi=-ps
            elif style=='idler':pi=ps.copy();ps=np.zeros(S)
            else:raise ValueError('Unknown static return phase pattern.')
        self.ps=np.exp(1j*ps);self.pi=np.exp(1j*pi)
        self.Ms=self.ps[:,None]*self.Es[self.wire];self.Mi=self.pi[:,None]*self.Ei[self.wire]
    def forward(self,s,i):
        si=self.a[None,:,None]*s[:,self.partner]-1j*self.epss[None,:,None]*s
        ii=self.b[None,:,None]*i+1j*self.epsi[None,:,None]*i[:,self.partner]
        return si[:,self.wire]*self.ps[None,:,None],ii[:,self.wire]*self.pi[None,:,None]


def source_native(op):
    F,h,g,m,S=op.f,op.h,op.g,op.m,op.sites;lt=np.arange(g)/g
    src=np.zeros((S,h,F),complex)
    for bi in range(h):
        arm=op.mix[bi]@np.exp(2j*np.pi*np.outer(np.arange(g),np.arange(g))/g)/g
        for a in range(m):
            src[op.station(bi,a),bi]=arm[a%g]@np.exp(-2j*np.pi*(lt[:,None]+(a//g)/m+op.uclock)*op.grid)/np.sqrt(m//g)
    return src

def adjoint_terminal(op):
    E=np.zeros((op.h,op.sites),complex)
    for bo in range(op.h):
        sites=op.station(bo,np.arange(op.m))
        E[bo,op.final_sites[sites]]=op.star_phase[bo]/np.sqrt(op.m)*np.sqrt(1-op.terminal_eps**2)
    return E

def compile_reflective(op,w):
    c=op.c;h,m,F,S,V,fs=op.h,op.m,op.f,op.sites,op.passes,op.FS;z=op.grid;addr=op.pump_u
    wt=np.array(w.reshape(h,F,h,F).transpose(0,2,1,3),dtype=complex)
    if c['isolation_db']<150 or op.terminal_eps>1e-7:
        le=bleed(op)
        for bo in range(h):
            for bi in range(h):wt[bo,bi,z,z]-=le[bo,bi]
    Ms=op.junction.Ms*op.ds;Mi=op.junction.Mi*op.di
    S0=source_native(op);E=adjoint_terminal(op);B=h*h*F
    sig=np.empty((V,S,h,F),complex);sig[0]=S0
    shift=np.exp(-2j*np.pi*(z[None,:]/op.n+(z-(F-1)/2)*op.known_s[:,None]))
    w2=(2*np.pi*c['pitch']/1000*(z-(F-1)/2))**2
    shift*=np.exp(-.5j*op.gdd_s[:,None]*w2)
    for t in range(1,V):sig[t]=np.einsum('pl,lif->pif',Ms,sig[t-1],optimize=True)*shift[:,None,:]
    r=addr[:,None]-z;indices=r.clip(0,F-1)
    pm=np.sinc(.001*c['pitch']*((z[None,:]-(F-1)/2)*c['walk_ps']+(indices-(F-1)/2)*(c['walk_ps']-c['idler_walk_ps'])))
    if np.min(abs(pm[(r>=0)&(r<F)]))<.01:raise ValueError('Required native pair lies near a phase-matching zero.')
    target=np.zeros((len(addr),h,h,F),complex)
    valid=(r>=0)&(r<F)
    for bo in range(h):
        for bi in range(h):
            target[:,bo,bi]=np.where(valid,wt[bo,bi,indices,z]*op.chirp[indices]*op.chirp[None,:]/(pm*op.out_native_h[indices]),0.)
    target=target.reshape(len(addr),B);coeff=np.zeros((fs,V,S),complex)
    idler_dispersive=np.any(op.known_i) or np.any(op.gdd_i)
    def assembled(r_freq=None):
        if r_freq is None:
            terminal=np.empty((V,h,S),complex);terminal[-1]=E
            for t in range(V-2,-1,-1):terminal[t]=terminal[t+1]@Mi
            return np.einsum('tos,tsif->oifts',terminal,sig.conj(),optimize=True).reshape(B,B)
        term=np.empty((V,F,h,S),complex);term[-1]=E[None,:,:]
        w2=(2*np.pi*c['pitch']/1000*(r_freq-(F-1)/2))**2
        idphase=np.exp(-2j*np.pi*(r_freq[:,None]-(F-1)/2)*op.known_i[None,:]-.5j*w2[:,None]*op.gdd_i[None,:])
        for t in range(V-2,-1,-1):term[t]=(term[t+1]*idphase[:,None,:])@Mi
        return np.einsum('tfos,tsif->oifts',term,sig.conj(),optimize=True).reshape(B,B)
    cond=0.;err=0.;indices_u=addr%fs
    if not idler_dispersive:
        A=assembled();sv=np.linalg.svd(A,compute_uv=False);cond=float(sv[0]/max(1e-18,sv[-1]))
        if cond>1e5:raise ValueError('Reflective optical coefficient map is ill-conditioned.')
        sol=np.linalg.solve(A,target.T).T
        err=float(np.linalg.norm(sol@A.T-target)/max(1e-14,np.linalg.norm(target)));coeff[indices_u]=sol.reshape(-1,V,S)
    else:
        for i,u in enumerate(addr):
            A=assembled(r[i]);lu,piv=lu_factor(A)
            if i in (0,len(addr)//4,len(addr)//2,3*len(addr)//4,len(addr)-1):
                sv=np.linalg.svd(A,compute_uv=False);cond=max(cond,float(sv[0]/max(1e-18,sv[-1])))
                if cond>1e5:raise ValueError('Dispersive reflected coefficient map is ill-conditioned.')
            v=lu_solve((lu,piv),target[i]);err=max(err,float(np.linalg.norm(A@v-target[i])/max(1e-14,np.linalg.norm(target[i]))))
            coeff[indices_u[i]]=v.reshape(V,S)
    wave=np.fft.ifft(coeff,axis=0)*fs*np.sqrt(2)/(np.sqrt(op.gain)*op.port**2)
    op.pumps=np.zeros((V,S,op.ns),complex);op.pumps[:,:,op.sl]=wave.transpose(1,2,0)
    op.total_launch_optical_pj=float(np.linalg.norm(wave)**2/(fs*op.slope))
    op.fit_history=[];op.walk_audit=[dict(all_input_banks=h,all_output_banks=h,all_basis_and_exterior_residual=err,condition=cond,
        frequency_dependent_idler=bool(idler_dispersive),modulation_slots=B,static_pump_power=float(np.linalg.norm(wave)**2/fs))]
