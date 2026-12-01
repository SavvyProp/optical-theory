"""Native x_j and y_r at the same frequency addresses with multimode
rectangular write + read pumps and one shared nonlinear interaction region.
"""
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import brentq
from bs_maps import grid, phys, nullres
from bs_blocks import matrices
from bs_modes import BRIGHTNESS,relative,record
from parametric import LP,S0,PUMP_PHOTON_PJ,RETURN,EFF,pack,adversaries
from shared_idler import f


def geometry(n,b,iskirt,yskirt,t):
    # Physical x_j, y_r both nominally  carrier − jΔ (orthogonal modes).
    # Coarse i_r = carrier_i + rNΔ. Write sums p=rN−j, read sums q=rN−r.
    g=grid(n,b,'coarse_output')
    idgrid=g['o'] if iskirt==0 else g['all_i']
    si=np.searchsorted(idgrid,g['o'])
    q=np.arange(b)*(n-1)
    y=np.unique((q[None,:]-idgrid[:,None]).ravel())
    wanted=-np.arange(b);yi=np.searchsorted(y,wanted)
    assert np.array_equal(y[yi],wanted)
    addr=idgrid[:,None]+y
    reader=np.isin(addr,q).astype(float)*t
    if yskirt==0:
        y=wanted; reader=reader[:,yi];yi=np.arange(b)
    elif np.isfinite(yskirt):
        distance=np.min(abs(y[:,None]-wanted),axis=1)
        reader*=np.exp(-distance/yskirt)[None,:]
    if 0<iskirt<np.inf:
        distance=np.min(abs(idgrid[:,None]-g['o']),axis=1)
        reader*=np.exp(-distance/iskirt)[:,None]
    return dict(g=g,i=idgrid,si=si,y=y,yi=yi,reader=reader,q=q,writer_skirt=iskirt,
                shape_strength_shift=float(np.mean(np.sum(abs(reader[si])**2,axis=1))))


def propagate(p,design):
    k,_=phys(p,design['g'],design['writer_skirt'])
    r=design['reader']; m=k@k.conj().T+r@r.conj().T
    q,u=np.linalg.eigh(m);q=np.maximum(q,0.);ev=np.sqrt(q)
    if max(ev)>45:raise ValueError('unphysical undepleted gain')
    f2=np.full_like(ev,.5); np.divide(np.cosh(ev)-1,q,out=f2,where=q>1.e-8)
    f1=np.ones_like(ev); np.divide(np.sinh(ev),ev,out=f1,where=ev>1.e-6)
    a=u.conj().T@k;z=r.conj().T@u
    all_y=(z*f2)@a
    ids=u@(a*f1[:,None])
    sel=design['yi'];c=z[sel]*f1
    qsel=c@c.conj().T
    spontaneous=float(np.sum(np.sinh(ev)**2));yv=float(np.linalg.norm(z*f1)**2)
    return all_y[sel],ids,qsel,spontaneous,all_y,yv


def compile(target,design,t,iters):
    u,s,v=np.linalg.svd(target,full_matrices=False);k2=design['shape_strength_shift']
    def inv(d):
        h=lambda a:t*a*f(a*a+k2)-d
        return 0. if d==0 else brentq(h,0.,max(1.,2*np.arcsinh(2*d/t)+1.))
    p=pack((u*np.array([inv(d) for d in s]))@v,design['g'])
    r=propagate(p,design);err=np.linalg.norm(r[0]-target)
    for _ in range(iters):
        dp=pack((target-r[0])/(t*f(k2)),design['g'])
        for step in (.75,.4,.2,.08,.025,.005,.001):
            try:new=propagate(p+step*dp,design)
            except ValueError:continue
            e=np.linalg.norm(new[0]-target)
            if e<err*(1-1.e-10):p+=step*dp;r=new;err=e;break
        else:break
        if err<1.e-8:break
    return p,r


def layer(w,b,t,iskirt,yskirt,iters,piunit,x):
    m,n=w.shape;d=geometry(n,b,iskirt,yskirt,t)
    sigs=np.array([np.linalg.norm(w[i:i+b],2) for i in range(0,m,b)]);split=sigs**2/np.sum(sigs**2)
    H=np.empty_like(w,complex);qs=[];pumps=[];groups=[];eps=[]
    for j,frac in enumerate(split):
        rows=w[j*b:(j+1)*b];tar=np.zeros((b,n),complex);tar[:len(rows)]=rows/(LP*np.sqrt(frac))
        p,(z,idle,q,spont,ally,yvac)=compile(tar,d,t,iters)
        z=z[:len(rows)];H[j*b:(j+1)*b]=LP*np.sqrt(frac)*z;qs.append(LP*q[:len(rows),:len(rows)])
        pe=piunit*(np.linalg.norm(p)/S0)**2; re=piunit*b*(t/S0)**2
        scale=BRIGHTNESS*LP*frac
        pair=scale*np.sum(abs(x@idle.T)**2,axis=1)+spont
        y=scale*np.sum(abs(x@ally.T)**2,axis=1)+yvac
        write=(pair-y)*PUMP_PHOTON_PJ;read=y*PUMP_PHOTON_PJ
        for energy,use in ((pe,write),(re,read)):
            pumps.append(energy);eps.append(use);groups.append(float(max(use)/energy))
    ps=np.asarray(pumps);ls=np.asarray(eps);means=ls[:,:17].mean(axis=1)
    total=ps.sum();res17=np.sum((ps+16*(ps-.99*RETURN*np.maximum(0.,ps-means)))/17)
    k=1000/(n*m*EFF)
    def name(z):return 'all' if np.isinf(z) else z
    return H,block_diag(*qs),dict(n=n,m=m,b=b,t=t,iskirt=name(iskirt),yskirt=name(yskirt),eunit_pj=piunit,
        branches=len(split),idler_modes=len(d['i']),output_internal_modes=len(d['y']),relative_basis=relative(H,w),
        partial_fresh_fj_mac=float(total*k),partial_resident17_fj_mac_lower=float(res17*k),
        max_shaped_load_fraction=max(groups[::2]),max_readout_load_fraction=max(groups[1::2]),
        shaped_pump_active_teeth=n*b,read_pump_active_teeth=b,full_idler_grid_thz=float(np.ptp(d['i']))*.025,
        full_y_grid_thz=float(np.ptp(d['y']))*.025,all_external_native_shift_mappers=0,
        native_polarization_rotation_or_port_switch=1)


def screen(n,m,b,t,iskirt,yskirt,iters,piunit,complex_w=False,seed=26112603):
    assert b<=min(n,m)
    w,v=matrices(n,m,seed)
    if complex_w:
        wi,vi=matrices(n,m,seed+1);w=(w+1j*wi)/np.sqrt(2);v=(v+1j*vi)/np.sqrt(2)
    x=adversaries(w,seed+2)
    h,q,r=layer(w,b,t,iskirt,yskirt,iters,piunit,x);z,q2,d=layer(v,b,t,iskirt,yskirt,iters,piunit,x@h.T)
    total=z@q@z.conj().T+q2
    return dict(first=r,second=d,complex_weights=complex_w,two_stage_basis=relative(z@h,v@w),
       independent_17col=relative(x[:17]@h.T@z.T,x[:17]@w.T@v.T),physical_row_null=nullres(z@h,v@w),
       noise_rms_native_units=float(np.sqrt(np.trace(total).real/(n*BRIGHTNESS))),
       pair_max_control_load_fraction=max(l[k] for l in (r,d) for k in ('max_shaped_load_fraction','max_readout_load_fraction')))


def r10():
    rows=[screen(n,m,b,t,iskirt,yskirt,iters,e,complex_w) for n,m,b in ((8,13,2),(16,8,2),(24,24,3),(32,16,3),(64,64,3))
          for t,iskirt,yskirt,iters,e,complex_w in ((1.5,0.,0.,0,.3,False),(1.5,0.,np.inf,0,.3,False),(1.5,.5,.5,6,.3,False),
          (1.5,.5,np.inf,6,.3,False),(2.,0.,np.inf,0,.3,True),(1.5,np.inf,np.inf,4,1.,False))]
    record(10,parent=9,name='Shared-idler DFG on exactly matching native input/output addresses with a B-tooth readout comb',
        hypothesis='Eliminate per-bin optical reindexing by setting y_r and x_r to the same carrier minus rΔ in distinct waveguide modes. Intermediate coarse idlers i_r=rN require B read-pump frequencies q_r=r(N−1) per group for direct native output.',
        construction='The shaped pump addresses i_r+x_j=rN−j uniquely. A second polarization/spatial pump family at q_r=i_r+y_r simultaneously drives the shared idler to all native y_r. The two pump sets overlap in frequency and MUST be independently selectable by a physical mode or tensor selection rule, or separated into two carrier bands followed by one global carrier translator. End-to-end numerical model uses the first option with a single fixed polarization converter at the public port. WDM interleaves disjoint blocks; no translating element per data bin. q shifts by native row offset per block. B≤N. Gate-free wrong readouts y=q_r−i_s are kept in the matrix R; target y still has only its intended read tone among selected idlers.',
        falsifier='Check full same-native transfer of H=R†f(KK†+RR†)K, including every allowed write idler and every generated readout y before output WDM. Count separate read and write pump depletion from signal populations and spontaneous quantum covariance, demultiplexing devices and all active addresses. Independent arbitrary complex W and multiple complex X are included. At ideal idler selection/all-y, each input idler drives B output frequencies, with only one native copy. The resulting B penalty must be measured, not erased by normalization.',
        conditions='All participants are optical; digital preparation may compile fresh W upstream and is unpriced. A fixed single-port polarization conversion is folded into 0.5 dB output loss; input collection is also 0.5 dB. Eunit is a hypothetical one-mode DFG energy, 25% delivery, 60k photons/native unit. Independent signal/output polarizations and shaped pump polarizations may not satisfy both nonlinear phase-matching conditions; ad hoc skirts are sensitivities. Ordinary unfiltered guide, finite and ideal spectral masks are explicit. A 17-column reuse schedule refreshes the surviving original-mode pump through one 0.8 dB return with 99% overlap; changed W loads fresh.',
        tested=rows)
if __name__=='__main__':r10()
