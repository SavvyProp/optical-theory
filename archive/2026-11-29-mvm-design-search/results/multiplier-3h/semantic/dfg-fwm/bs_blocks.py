"""General rectangular two-band FWM Bragg scattering with explicit cross terms.

Native x is frequency-dilated by B and recohered into the stage output via
contiguous row slots. A reference offset steers each block to its native rows.
A device without an internal idler selector also populates all neighboring
frequencies; the selected rows are sliced only AFTER the unitary coupling.
"""
from math import ceil, sqrt
import numpy as np
from bs_modes import BRIGHTNESS, PHOTON_FJ, relative, record


def matrices(n,m,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n,m]))
    w=rng.normal(size=(m,n)); w/=np.linalg.norm(w,axis=1,keepdims=True)
    v=rng.normal(size=(n,m)); v/=np.linalg.norm(v,axis=1,keepdims=True)
    return w,v


def cross_kernel(p,n,block,skirt):
    # Program index l-B*j unique for l=0...B-1. Full emitted idler family
    # spans 2B(n-1)+B. Outer idler bins can remix data before any output filter.
    l=np.arange(-block*(n-1),block*n)
    base=block*(n-1)
    addr=l[:,None]-block*np.arange(n)+base
    valid=(addr>=0)&(addr<len(p)); kk=p[np.clip(addr,0,len(p)-1)]*valid
    distance=np.maximum.reduce([np.zeros(len(l)), -l,l-(block-1)])
    if skirt==0:
        return kk[base:base+block], np.arange(block)
    if np.isfinite(skirt):
        kk *= np.exp(-distance/skirt)[:,None]
    return kk, base+np.arange(block)


def transfer(p,n,block,skirt):
    k,take = cross_kernel(p,n,block,skirt)
    cov=k.T@k
    sq,z=np.linalg.eigh(cov)
    singular=np.sqrt(np.maximum(sq,0.))
    f=np.sinc(singular/np.pi)
    out=(k[take]@z*f)@z.T
    # Fields in all bins are available for an all-idler pump/depletion audit.
    allpower=float(np.sum(np.sin(singular)**2))
    return out,allpower


def pattern(d):
    # p indexed by ascending frequency; each B-wide chunk contains a reversed
    # input-column ordering with the ordinary output row order.
    return d.T[::-1].ravel()


def invert(block_target,b,skirt,iters,seed):
    r,n=block_target.shape
    target=np.zeros((b,n)); target[:r]=block_target
    u,s,v=np.linalg.svd(target,full_matrices=False)
    if np.max(s)>1+1e-10: raise ValueError("Selected transfer must be a contraction.")
    k=(u*np.arcsin(np.clip(s,0,1)))@v
    p=pattern(k)
    # Static compile optimizes linear transfer over all basis inputs. Restart
    # if the gradient-free update cannot decrease error; no test labels used.
    h,power=transfer(p,n,b,skirt)
    best=np.linalg.norm(h-target)
    performed=0
    for i in range(iters):
        err=pattern(target-h)
        accepted=False
        for step in (1.,.5,.25,.1,.03):
            p2=p+step*err
            h2,power2=transfer(p2,n,b,skirt)
            score=np.linalg.norm(h2-target)
            if score<best*(1-1e-10):
                p,h,power,best=p2,h2,power2,score
                accepted=True;break
        if not accepted or best<=1.e-10:break
        performed=i+1
    return h[:r],dict(abs_operator_residual=float(best),total_incident_matched_pump_norm=float(np.linalg.norm(p)),
                      total_first_order_area_norm=float(np.linalg.norm(k)),all_idler_power_norm=power,
                      selected_power_norm=float(np.linalg.norm(h[:r])**2),updates=performed)


def run(w,b,skirt,contrast=1.,iters=0):
    m,n=w.shape
    inds=[np.arange(i,min(i+b,m)) for i in range(0,m,b)]
    sigma=np.array([np.linalg.norm(w[ii],2) for ii in inds])
    total=sigma@sigma
    power_split=sigma**2/total
    # Single loop-free variable splitter banks; matches common external gain.
    # 0.5 dB dilation & routing ingress, 0.5 dB native collection egress.
    utility=10**(-1./10)
    gain=total/(contrast**2*utility)
    result=[]; details=[]
    for split, top, ii in zip(power_split,sigma,inds):
        h, d=invert(w[ii]*contrast/top,b,skirt,iters,0)
        result.append(h*np.sqrt(gain*split*utility))
        details.append(d)
    op=np.vstack(result)
    # Per block, the norm of the programmed weight comb fixes the product
    # of reference and weight powers; optimally equal energies minimize sum.
    # At 1 pJ of both beams total per pi/2 norm the total scales linearly.
    pump=sum(d['total_incident_matched_pump_norm'] for d in details)/(np.pi/2)
    amp_wall=max(0.,1-1/gain)*m*BRIGHTNESS*PHOTON_FJ/.121
    units=m*n
    r17=(1+16*(1-.99*10**(-.8/10)))/17.
    selected=sum(d['selected_power_norm'] for d in details)
    allout=sum(d['all_idler_power_norm'] for d in details)
    return op, dict(n_in=n,n_out=m,per_guide_rows=b,groups=len(inds),contrast=contrast,
        allowed_internal_skirt_bins="all" if not np.isfinite(skirt) else skirt,
        max_compile_iters=iters, basis_rms=relative(op,w), native_gain_db=float(10*np.log10(gain)),
        usable_mean_idler_fraction=selected/allout, pumped_teeth=b*n, distinct_tunable_reference_offsets=len(inds),
        total_source_addresses_if_reference_counted=b*n+len(inds),
        pump_span_thz=(b*n-1)*.025, dilated_signal_span_thz=(n-1)*b*.025,
        raw_idler_span_thz=(2*b*(n-1)+b-1)*.025,
        useful_macs_per_visit=n*m/len(inds), visits_per_vector=len(inds),
        nominal_parallel_compute_guides=len(inds), electronic_readers=0,
        aggregate_pi2_energy_units=pump,
        fresh_partial_fj_mac_if_pi2_1pj=(1000*pump/.25+amp_wall)/units,
        resident_17_partial_fj_mac_if_pi2_1pj=(1000*pump*r17/.25+amp_wall)/units,
        amp_only_noise_in_native_units=sqrt(max(gain-1,0)/(2*BRIGHTNESS)), max_updates=max(d['updates'] for d in details))


def screen(n,m,b,skirt,contrast=1.,iters=0,seed=26112603):
    w,v=matrices(n,m,seed)
    a,ar=run(w,b,skirt,contrast,iters); z,zr=run(v,b,skirt,contrast,iters)
    eye=np.eye(n); pos=np.vstack([np.sqrt(3)*np.sign(row) for row in w[:4]])
    rng=np.random.default_rng(seed+2)
    x=rng.uniform(-1,1,(64,n))+1j*rng.uniform(-1,1,(64,n))
    y=x@a.T
    # Independent X columns rather than the singular-mode / repeated same-vector test.
    return dict(first=ar, second=zr, oracle_two_stage_rms=relative(z@a,v@w),
        independent_complex_matrix_batch_rms=relative(y@z.T,x@w.T@v.T), 
        coherent_cancellation_test='pair basis controls all linear coherent cancellations in operator norm',
        aligned_relative_error=relative(pos@a.T@z.T,pos@w.T@v.T),
        two_stage_relative_operator_norm=float(np.linalg.norm(z@a-v@w,2)/np.linalg.norm(v@w,2)),
        pair_net_gain_available_20db=bool(max(ar['native_gain_db'],zr['native_gain_db'])<=20))


def round_five():
    rows=[screen(n,m,b,skirt,c,iterations) for n,m,b in ((8,5,2),(8,16,4),(16,9,2),(24,48,4),(48,24,4),(64,64,4))
          for skirt in (0.,.25,1.,float('inf')) for c,iterations in ((.85,0),(.85,8),(.35,8))]
    record(5,parent=3,name="Rectangular strong Bragg-scattering blocks with frequency-dilated input and steered native idlers",
           hypothesis="An independent B×N coupling fits exactly into BN programmed pump teeth by placing input on every Bth frequency and target idlers on B adjacent native teeth. Compile arcsin singular values for strong conversion; optimize the full-band coupling when leakage idlers exist.",
           construction="Use dispersive optical frequency scaling to map the input N-tooth packet to a B-spaced grid and split it over ceil(M/B) branches with power proportional to each rectangular block operator norm squared. Tunable fixed reference offset moves each output block to adjacent native frequencies. The last B bins may be partly unused. Each unitary BS interaction is followed by M-way collection onto the original data port.",
           falsifier="Weak-band identity does not constrain the strong nonlinear transfer after off-target idlers remix. Propagate the whole 2B(N−1)+B idler grid through U sin(S) Vᵀ, then select; compare ideal zero-skirt internal coupler, finite smooth leakage and uniform all-idler guide. Compile only from W independently of X. Insufficient native gain, pump span or strong-conversion precision disallows the operating point.",
           assumptions="25 GHz native pitch; engineered temporal-envelope magnifier restores T on output, with ideal 0.5 dB each ingress/collection; clock/dispersion cost unpriced. 1 pJ total optical FWM pump energy for pi/2 at unit norm is hypothetical; pumps undepleted in this block model. Residual shaping, quantum XPM, bright-mode maximum output load, noise and saturation remain open. Gamma=0 internal selection is ideal. Reference offsets counted even though only one is lit per guide.",
           application="Arbitrary real M×N W over independent complex input columns; round-trip cascade N×M second target separately programmed, fresh W and W×X, B partial last block. Fixed W reused over 17 independent columns with one .8dB return, 99% in-mode pump survival.",
           tested=rows)
if __name__=='__main__': round_five()
