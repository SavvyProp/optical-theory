"""One-guide cascaded DFG using a driven common idler to transfer x to y.

Each idler couples to x through a shaped pump A and to a mirror-frequency y
through a common monochromatic pump t. The public linear transfer is
t* f(AA†+|t|²I)A with f(q)=(cosh(sqrt(q))-1)/q. With arbitrary rectangular
A this transfer can be inverted in the singular basis before saturation.
"""
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import brentq
from bs_maps import grid, phys, nullres
from bs_blocks import matrices
from bs_modes import BRIGHTNESS, relative, record
from parametric import LP,S0,PUMP_PHOTON_PJ,RETURN,EFF,pack,adversaries


def f(q):
    return 2*(np.sinh(np.sqrt(q)/2)/np.sqrt(q))**2


def transfer(a,t):
    return t*a*f(a*a+t*t)


def invscalar(d,t):
    if d==0:return 0.
    return brentq(lambda a:transfer(a,t)-d,0.,max(1.,2*np.arcsinh(2*d/t)+1.),xtol=1.e-13)


def propagate(p,g,skirt,t):
    k,select=phys(p,g,skirt)
    l,n=k.shape;u,s,v=np.linalg.svd(k,full_matrices=False)
    r=np.hypot(s,t)
    if max(r)>50:raise ValueError('unphysical undepleted hyperbolic gain')
    f1=np.sinh(r)/r;base=np.sinh(t)/t
    y=(u*transfer(s,t))@v
    # idler† is created by the input signal with coefficient f1 K.
    idler=(u*(s*f1))@v
    # Normally ordered y-noise from I† vacuum, with all mirror y bins present.
    us=u[select]
    noise=t*t*((us*(f1**2-base**2))@us.conj().T+base**2*np.eye(len(select)))
    spontaneous=float(np.sum(np.sinh(r)**2)+(l-len(s))*np.sinh(t)**2)
    return y[select],idler,noise,spontaneous,y


def compile(target,g,skirt,t,iters):
    u,s,v=np.linalg.svd(target,full_matrices=False)
    p=pack((u*np.array([invscalar(d,t) for d in s]))@v,g)
    z,idler,q,spont,ally=propagate(p,g,skirt,t);err=np.linalg.norm(z-target);nup=0
    # Near zero, dH/dp = t*f(t²), used as simple approximate inverse preconditioner.
    for _ in range(iters):
        delta=pack((target-z)/(t*f(t**2)),g)
        for alpha in (.75,.4,.2,.08,.025,.005,.001):
            try:hn,inew,qnew,snew,anew=propagate(p+alpha*delta,g,skirt,t)
            except ValueError:continue
            e=np.linalg.norm(hn-target)
            if e<err*(1-1.e-10):
                p+=alpha*delta;z,idler,q,spont,ally=hn,inew,qnew,snew,anew;err=e;nup+=1;break
        else:break
        if err<1.e-8:break
    return p,z,idler,q,spont,ally


def layer(w,b,t,skirt,iters,piunit,inputs,layout='coarse_output'):
    m,n=w.shape;g=grid(n,b,layout);sigs=np.array([np.linalg.norm(w[i:i+b],2) for i in range(0,m,b)])
    split=sigs**2/np.sum(sigs**2)
    H=np.empty_like(w,complex);qrows=[];pump=[];deplete=[];refd=[];shape_d=[];fracsel=[]
    for group,frac in enumerate(split):
        rows=w[group*b:(group+1)*b];target=np.zeros((b,n),complex)
        target[:len(rows)]=rows/(np.sqrt(frac)*LP)
        p,z,idl,q,spont,ally=compile(target,g,skirt,t,iters)
        z=z[:len(rows)];q=q[:len(rows),:len(rows)]
        H[group*b:(group+1)*b]=np.sqrt(frac)*LP*z
        qrows.append(LP*q)
        eprog=piunit*(np.linalg.norm(p)/S0)**2;emono=piunit*(t/S0)**2
        pump.append(eprog+emono)
        scale=BRIGHTNESS*LP*frac
        # A pump photon creates each pair and every y photon uses the monochromatic
        # control by construction. y includes all reader-generated spectator modes.
        total=scale*np.sum(abs(inputs@idl.T)**2,axis=1)+spont
        ystim=scale*np.sum(abs(inputs@ally.T)**2,axis=1)
        # Full emitted Y noise trace from all mirror-bin readout modes. The
        # non-target modes are required for a lower bound on separate controls.
        k,_=phys(p,g,skirt);s=np.linalg.svd(k,compute_uv=False);r=np.hypot(s,t)
        yvac=t*t*(np.sum((np.sinh(r)/r)**2)+(k.shape[0]-len(s))*(np.sinh(t)/t)**2)
        ytot=ystim+yvac
        consumed=total*PUMP_PHOTON_PJ
        rd=ytot*PUMP_PHOTON_PJ;wd=(total-ytot)*PUMP_PHOTON_PJ
        deplete.append(consumed);refd.append(float(np.max(rd)/emono));shape_d.append(float(np.max(wd)/eprog))
        fracsel.append(float(np.linalg.norm(z)**2/np.linalg.norm(ally)**2))
    p=np.asarray(pump);loss=np.vstack(deplete);consume=np.mean(loss[:,:17],axis=1)
    resident=(p+16*(p-.99*RETURN*np.maximum(0,p-consume)))/17
    factor=1000/(n*m*EFF)
    return H,block_diag(*qrows),dict(n=n,m=m,b=b,t=t,skirt='all' if not np.isfinite(skirt) else skirt,
        eunit_pj=piunit,compute_guides=len(split),shaped_teeth=n*b,mono_teeth_per_guide=1,linear_error=relative(H,w),
        min_useful_y_fraction=min(fracsel),partial_fresh_fj_mac=float(p.sum()*factor),
        partial_resident17_fj_mac_lower=float(resident.sum()*factor),
        max_required_combined_pump_fraction=float(np.max(loss/p[:,None])),
        max_required_mono_pump_fraction=max(refd),max_required_weight_pump_fraction=max(shape_d),
        coherent_net_signal_gain_native_db=0.,native_input_output_rail_count=1,interior_optical_bands=3,
        native_spectral_mapper_channels=n if layout=='coarse_input' else m)


def screen(n,m,b,t,skirt,its,piunit,complex_w=False,layout='coarse_output',seed=26112603):
    w,v=matrices(n,m,seed)
    if complex_w:
        wi,vi=matrices(n,m,seed+1);w=(w+1j*wi)/np.sqrt(2);v=(v+1j*vi)/np.sqrt(2)
    x=adversaries(w,seed+2)
    h,q,a=layer(w,b,t,skirt,its,piunit,x,layout);z,q2,d=layer(v,b,t,skirt,its,piunit,x@h.T,layout)
    total=z@q@z.conj().T+q2
    return dict(first=a,second=d,complex_weights=complex_w,layout=layout,
        all_basis=relative(z@h,v@w),independent_17_complex=relative(x[:17]@h.T@z.T,x[:17]@w.T@v.T),
        physical_null_rows=max(nullres(h,w),nullres(z@h,v@w)),
        mean_complex_noise_units=float(np.sqrt(np.trace(total).real/(n*BRIGHTNESS))),
        worst_output_noise_units=float(np.sqrt(max(np.diag(total).real)/BRIGHTNESS)),
        max_required_either_pump=max(t[k] for t in (a,d) for k in ('max_required_mono_pump_fraction','max_required_weight_pump_fraction')))


def r9():
    rows=[screen(n,m,b,t,skirt,its,e,complex_w) for n,m,b in ((8,13,2),(16,8,2),(24,24,3),(32,16,3),(64,64,3))
          for t,skirt,its,e,complex_w in ((.75,0.,0,.3,False),(1.5,0.,0,.3,False),(2.5,0.,0,.3,True),(2.5,.4,5,.3,False),(2.5,1.,5,.3,False),(2.5,float('inf'),7,1.,False),(2.5,0.,0,1.,True))]
    record(9,parent=8,name='One-guide dense nonconjugating matrix block by jointly pumped internal DFG into a shared idler',hypothesis='Two phase-conjugating interactions can occur inside a single pumped guide. Place x and y in independently addressable internal bands coupled to the same idler I; the x→y element is complex linear, monotone in freely programmable singular amplitudes, and has built-in gain.',
        construction='In the three-band guide, C=[A,tI] couples data bands x and y to idlers. B bright output coordinates are mirrored w.r.t. the readout pump so its single tooth connects every I_r→y_r. A shaped N×B-address pump writes I_r←x_j. The all-order Bogoliubov transfer is t f(AA†+t²I)A, f(q)=(cosh√q−1)/q. Invert the scalar singular response numerically and assemble the programmed complex pump. Native split/input and collection loss are included in the target. Frequency-subset routing restores native y. No receiver or separate terminal amplifier is assumed; photon energy enabling the gain comes from both controls.',
        falsifier='Simulate every ordinary idler and its associated mirror y, not just a second-order approximation. Calculate per-control Manley–Rowe demands: every generated y photon requires the mono pump; every other created pair draws the shaped pump. A value >1 rejects nominal pump capacity, and loading well below one remains required for an undepleted fit. Include spontaneous output covariance from the full parametric unitary and tally unused target-band power. Sum-pump optical filtering and independent phase matching of the two desired band combinations are unproven.',
        conditions='Three internal frequency/polarization bands and two independently controlled pump bands must coexist in a single poled/dispersion-engineered guide, avoiding accidental overlapping phase matches. One way to set disjoint carriers places the two sum-pump bands farther apart than all programmed teeth. Half-dB power loss both at ingress and collection. DFG unit pump energies are sensitivities, aggregate loading of all B components is tested. Same W over 17 independently varying X columns returns 99% of shape surviving 0.8 dB storage after irreversibly transferred photon energy. Finite energy after weighting is handled, not energy already transferred. Losses and costs of reindexing, library setting, shot-noise-independent excess effects remain open.',
        tested=rows)
if __name__=='__main__':r9()
