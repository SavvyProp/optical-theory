"""Matrix-dependent *necessary* passivity bound for every composite BS drive
that repeats one unmodified raw W pump shape up to global scale and phase.
"""
import numpy as np
from math import ceil,sqrt
from bs_maps import grid,phys,nullres
from bs_blocks import matrices
from bs_modes import relative,record
from parametric import adversaries,pack


def complete(w,b,skirt,guard):
    m,n=w.shape;g=grid(n,b,'coarse_output')
    if guard is None:
        s=np.arange(n);i=g['all_i'].copy()
    else:
        s=np.arange(-guard,n+guard);i=np.arange(g['all_i'][0]-guard,g['all_i'][-1]+guard+1)
    if skirt==0:
        i=g['o'];ids=np.arange(len(i))
    else:ids=np.searchsorted(i,g['o'])
    ds=np.min(abs(i[:,None]-g['o']),axis=1)
    wl=np.ones(len(i)) if not np.isfinite(skirt) or skirt==0 else np.exp(-ds/skirt)
    # Data supports ghost bins only when specified. Input-column restriction
    # changes the independent-singular-value bound; distinguish that case.
    a=i[:,None]-s[None,:]+n-1;valid=(a>=0)&(a<n*b);idx=np.clip(a,0,n*b-1)
    res=[]
    for k in range(0,m,b):
        ww=w[k:k+b];tar=np.zeros((b,n),complex);tar[:len(ww)]=ww
        p=pack(tar,g);K=p[idx]*valid*wl[:,None]
        u,sv,v=np.linalg.svd(K,full_matrices=False);sel=ids[:len(ww)]
        res.append(dict(u=u[sel],s=sv,v=v,npayload=n,sin=np.searchsorted(s,np.arange(n)),width=len(ww),
                        exact_bound=(guard in (None,0)),pump=p))
    return res


def eff(parts,fun):
    return np.vstack([((q['u']*fun(q['s']))@q['v'])[:,q['sin']] for q in parts])


def raw_targets(n,m,kind,seed):
    w,v=matrices(n,m,seed)
    def revise(x):
        m,n=x.shape;rng=np.random.default_rng(seed+3+m)
        if kind=='dense':return x
        if kind=='orthogonal_rows':
            h=np.linalg.qr(rng.normal(size=(max(n,m),max(n,m))))[0]
            ans=h[:m,:n]
        elif kind=='nearly_rank_one':
            row=np.sign(rng.normal(size=n));col=np.sign(rng.normal(size=m))
            ans=col[:,None]*row[None,:]/sqrt(n)+.01*x
        elif kind=='spiky':
            ans=.075*x;ans[np.arange(m),np.arange(m)%n]+=1.
        elif kind=='flat_chirp':
            j=np.arange(m)[:,None];k=np.arange(n)
            ans=np.exp(1j*np.pi*((k*k+j*k)/n+.47*j))+1.e-3j*x
        elif kind=='complex_dense':
            ans=x+1j*rng.normal(size=(m,n))/sqrt(n)
        else:raise ValueError(kind)
        return ans/np.linalg.norm(ans,axis=1,keepdims=True)
    return revise(w),revise(v)


def tested(n,m,b,skirt,c,kind,lossdb=1.,guard=None):
    w,v=raw_targets(n,m,kind,26112603);a=complete(w,b,skirt,guard);d=complete(v,b,skirt,guard)
    x=adversaries(w,26112603)
    line=lambda s:c*s
    clip=lambda s:np.minimum(c*s,1.)
    sine=lambda s:np.sin(c*s)
    h=eff(a,clip)/c;z=eff(d,clip)/c
    h0=eff(a,sine)/c;z0=eff(d,sine)/c
    assert relative(eff(a,line)/c,w)<1.e-10
    # Each u_selected maps one singular direction with squared weight
    # ||P u_j||². The directions V_j stay orthogonal on the native input
    # only for full input row space (no independently occupied ghost modes).
    val=lambda block:np.sqrt(sum(float(np.sum(np.sum(abs(q['u'])**2,axis=0)*np.maximum(c*q['s']-1,0)**2)) for q in block))
    gain_db=lambda g:10*np.log10(ceil(g/b)/c**2)+lossdb
    return dict(n=n,m=m,b=b,skirt='all' if not np.isfinite(skirt) else skirt,c=c,target=kind,
        first_gain_db=float(gain_db(m)),second_gain_db=float(gain_db(n)),
        first_exact_best_possible_relative_frobenius=val(a)/(c*np.linalg.norm(w)) if a[0]['exact_bound'] else None,
        second_exact_best_possible_relative_frobenius=val(d)/(c*np.linalg.norm(v)) if d[0]['exact_bound'] else None,
        raw_single_traversal_pair=relative(z0@h0,v@w),optimistic_separately_clipped_pair=relative(z@h,v@w),
        clipped_independent_X=relative(x[:17]@h.T@z.T,x[:17]@w.T@v.T),
        clipped_adversarial_X=relative(x[17:]@h.T@z.T,x[17:]@w.T@v.T),clipped_null=nullres(z@h,v@w),
        max_full_band_singular_value=max(max(q['s']) for q in a+d),
        matrix_independent_settings=True,identical_raw_pumps_each_visit=True,
        raw_guard_modes=guard,raw_weight_addresses_per_guide=max(n,m)*b)


def r12():
    rows=[tested(n,m,b,s,c,k) for n,m,b in ((16,24,2),(32,16,3),(64,64,3),(96,96,1),(128,128,1),(32,32,6))
          for k in ('dense','complex_dense','orthogonal_rows','nearly_rank_one','spiky','flat_chirp')
          for s in (0.,.7,float('inf')) for c in (.35,.55,.75)]
    record(12,parent=11,name='Raw-weight reused-pump composite Bragg scattering and its best-possible passive modal bound',
       hypothesis='Forgo matrix-dependent SVD/strong-coupling pump compilation. Reuse an optically supplied raw W block, retuning only its global phase and scalar power. Multiple coherent interactions with the same coupling K can synthesize a modal response h(s), s a singular value of K.',
       construction='For each B×N raw-weight block send contiguous native x to coarse idlers on rN via p[rN−j]=W[r,j]. Input splitter is uniformly 1/G for all matrices; use one matrix-independent terminal gain G/(c²·transmission). No W-dependent spectral masks or split settings, only fixed architecture calibration. Keep all idler/data modes coherently between repeated visits. Rectangular W and arbitrary independent complex X are tested. An optical frequency reindexer still maps the chosen idlers to native output.',
       exact_bound='For full supported data space on N input frequencies, any phase sequence with the same K has transfer U diag(h_j) V† with |h_j|≤1. The minimum squared output-Frobenius error over even independently adjustable h_j is Σ_j ||P_sel u_j||² max(c s_j−1,0)². The independently optimal h_j=min(c s_j,1) fit may not be representable by one pulse sequence. This is a lower bound on single-stage error, not an unconditional two-stage lower bound. W† input subspace truncation with additional unoccupied signal frequencies destroys the orthogonality step; those cases are explicitly excluded from the bound.',
       falsifier='A per-layer bound over 10% rejects every raw-shape scalar/phase composite on that modeled trace, even at infinite depth. Below-threshold alone is inconclusive. Compare uncorrected sin, mathematical clip, native gain up to 20 dB and adversarial near-rank-one but full-rank matrices, orthogonal rows, sparse-like dense rows and complex chirps. Loss per repeated section, pump action, band span, precision, readout mapper and active amplifier noise still need testing.',
       conditions='Arbitrary full matrices with row norms one (overall physical scale separately). Up to 516 active addresses benchmark; raw high-index frequencies fixed at 25 GHz. Skirts are internal attenuations. No source/energy claim in this bound. A single reshaped electronic/optical coefficient bank can defeat the bound by changing its mode basis; this diagnostic is solely for an unmodified raw W supplied in optical format.',tested=rows)
if __name__=='__main__':r12()
