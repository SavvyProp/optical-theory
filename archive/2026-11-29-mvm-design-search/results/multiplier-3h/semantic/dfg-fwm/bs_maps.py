"""Compare input- and output-dilated frequency layouts at equal BN pump teeth.

A plain two-band, number-conserving BS-FWM has K[l,j]=p[l-s_j]; all emitted
idler modes participate until the *end* of its coherent interaction.
"""
from math import ceil
import numpy as np
from bs_blocks import matrices
from bs_modes import BRIGHTNESS,PHOTON_FJ,record,relative


def grid(n,b,layout):
    s=np.arange(n)*(b if layout=="coarse_input" else 1)
    o=np.arange(b)*(1 if layout=="coarse_input" else n)
    d=o[:,None]-s
    idx=d-d.min()
    assert np.array_equal(np.sort(idx.ravel()),np.arange(n*b))
    all_i=np.arange(d.min()+s.min(),d.max()+s.max()+1)
    addr=all_i[:,None]-s-d.min()
    sel=o-all_i.min()
    distance=np.min(abs(all_i[:,None]-o),axis=1)
    return dict(s=s,o=o,idx=idx,addr=addr,all_i=all_i,sel=sel,distance=distance)


def phys(p,g,skirt):
    a=g['addr']
    k=p[np.clip(a,0,len(p)-1)]*((a>=0)&(a<len(p)))
    if skirt==0:
        return k[g['sel']],np.arange(len(g['sel']))
    if np.isfinite(skirt):k*=np.exp(-g['distance']/skirt)[:,None]
    return k,g['sel']


def convert(p,g,skirt):
    k,sel=phys(p,g,skirt)
    sv2,v=np.linalg.eigh(k.T@k); sv=np.sqrt(np.maximum(sv2,0))
    a=(k[sel]@v*np.sinc(sv/np.pi))@v.T
    return a,float(np.sum(np.sin(sv)**2))


def mask(k,g):
    ans=np.empty(k.size); ans[g['idx']]=k
    return ans


def program(t,g,skirt,iters):
    u,s,v=np.linalg.svd(t,full_matrices=False)
    p=mask((u*np.arcsin(np.clip(s,0,1)))@v,g)
    h,total=convert(p,g,skirt)
    score=np.linalg.norm(h-t)
    for i in range(iters):
        delta=mask(t-h,g)
        for scale in (1.,.5,.25,.125,.05):
            h2,total2=convert(p+scale*delta,g,skirt)
            new=np.linalg.norm(h2-t)
            if new<score*(1-1.e-12):
                p+=scale*delta; h,total,score=h2,total2,new
                break
        else: break
        if score<1.e-10:break
    return p,h,total


def evaluate(w,b,layout,skirt,c,iters):
    m,n=w.shape;g=grid(n,b,layout)
    programs=[]; H=np.empty_like(w);pump=raw=selected=0.
    sigmas=np.array([np.linalg.norm(w[i:i+b],2) for i in range(0,m,b)])
    split=sigmas**2/np.sum(sigmas**2)
    one_way=10**(-1./10); gain=np.sum(sigmas**2)/(c*c*one_way)
    for k,(sig,f) in enumerate(zip(sigmas,split)):
        rows=w[k*b:(k+1)*b]; t=np.zeros((b,n));t[:len(rows)]=rows*c/sig
        p,h,allpower=program(t,g,skirt,iters);raw+=allpower
        H[k*b:(k+1)*b]=h[:len(rows)]*np.sqrt(f*one_way*gain)
        selected+=np.linalg.norm(h[:len(rows)])**2;pump+=np.linalg.norm(p)/(np.pi/2)
        programs.append(p)
    qf=1000*pump/.25/(m*n);af=max(0,1-1/gain)*BRIGHTNESS*PHOTON_FJ/.121/n
    eta=.99*10**(-.8/10)
    native_mappers=n if layout=="coarse_input" else m
    return H,dict(shape=[m,n], b=b,layout=layout,rows_in_final=len(rows),branches=len(sigmas),contrast=c,
        skirt="all" if not np.isfinite(skirt) else skirt,iters=iters,rel=relative(H,w),
        max_gain_db=float(10*np.log10(gain)),useful_fraction=selected/raw,spectral_width_thz=dict(
        native_input=(n-1)*.025,pump=(n*b-1)*.025,internal_input=float(np.ptp(g['s']))*.025,
        selected_idler=float(np.ptp(g['o']))*.025,all_idler=float(np.ptp(g['all_i']))*.025),
        native_reindex_relevant_channels=native_mappers,notional_full_parallel_guides=len(sigmas),
        per_guide_complex_multiply_sums=n*b,cap_required_weight_comb=n*b,
        active_single_reference_tones=1,distinct_native_reference_offsets=len(sigmas),
        pump_fj_mac_at_pi2_1pj=qf,amp_fj_mac=af,fresh_partial_at_1pj=qf+af,
        resident17_partial_at_1pj=qf*(1+16*(1-eta))/17+af,
        amp_only_unit_field_noise=float(np.sqrt((gain-1)/(2*BRIGHTNESS))))


def nullres(h,w):
    # Each signed input lies in the intended row's null while other rows
    # carry normal signal. The metric is a native unit amplitude, no divide by zero.
    worst=0.
    for i,row in enumerate(w):
        order=np.argsort(abs(row))[-2:];a,b=order
        x=np.zeros(len(row),dtype=row.dtype);x[a]=1.;x[b]=-row[a]/row[b]
        worst=max(worst,abs((h[i]-row)@x))
    return float(worst)


def screen(n,m,b,layout,skirt,c,iters,seed=26112603):
    w,v=matrices(n,m,seed)
    h,first=evaluate(w,b,layout,skirt,c,iters); z,second=evaluate(v,b,layout,skirt,c,iters)
    rng=np.random.default_rng(seed)
    x=rng.uniform(-1,1,(17,n))+1j*rng.uniform(-1,1,(17,n))
    batch=relative(x@h.T@z.T,x@w.T@v.T)
    return dict(first=first,second=second,all_basis_pair=relative(z@h,v@w),
                independent_complex_17col_pair=batch,
                max_single_stage_null_row_error=max(nullres(h,w),nullres(z,v)),
                max_pair_null_row_error=nullres(z@h,v@w),
                max_gain_db=max(first['max_gain_db'],second['max_gain_db']),
                max_raw_bandwidth_thz=max(first['spectral_width_thz']['all_idler'],second['spectral_width_thz']['all_idler']))


def round6():
    rows=[screen(n,m,b,layout,skirt,c,8) for n,m,b in ((8,17,2),(12,7,3),(16,32,4),(24,48,4),(48,24,4),(64,64,4),(48,80,3))
          for layout in ('coarse_input','coarse_output') for skirt in (0.,1.,float('inf')) for c in (.55,.85)]
    record(6,parent=5,name='Native-input Bragg-scattering blocks with coarse idler addresses and static optical recompression',
       hypothesis='Use contiguous native input bins and target idlers separated by N to represent B arbitrary rows per number-conserving mixer; evaluate the reduction in idler span and extra optical recompression.',
       construction='For input j and output row r choose i_r=rN, and program the shaped beam at d=rN−j. Every B×N pair has a unique address, including partial final groups. A single fixed reference enables BS-FWM mixing. WDM routing and fixed frequency-bin translation coalesce selected coarse bins at native row frequencies before the optical port. Variable input splits are proportional to each block spectral norm squared; one shared terminal optical amplifier per layer.',
       falsifier='Propagate into every idler with the full strong-conversion matrix before filtering. Sweep flat or internal excluded-mode attenuation. Reprogram W separately from X and test basis, independent complex columns and signed inputs whose target row cancels exactly. Count required span and maximum gain for both rectangular directions.',
       constraints='25 GHz pitch, 6.5 THz archived accepted-band benchmark; the explicit all-idler span may exceed the engineered usable bandwidth. Common matched 1 dB fixed collection/translating loss for layout comparison; actual optical reindexing energy/parts are open. One phase-stable branch per block, or one modulator/mixer plus ceil(M/B) storage slots for time sharing. Cache each weight mask in its own slot for 17 independent columns at .8 dB return and 99% mode survival. Fresh Eπ/2 sensitivity 1 pJ both beams, 25% wall-to-delivered and 12.1% wall-to-added light. Undepleted and ideal linear in X.',
       comparison='Coarse-input (previous candidate) needs a shared N-channel spectral dilation; coarse-output requires optical reindexing at M collected channels, with G distinct block offsets. Count addresses separately from translator devices. Dense linear operator precision alone cannot price full-system gain, pump exhaustion, timing, potential cross-family phase matching or loaded cells.',tested=rows)
if __name__=='__main__':round6()
