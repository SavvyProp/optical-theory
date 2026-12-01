"""Two matched independent color pairs exchange photons with one physical weight pump."""
import json
import sys
from datetime import datetime,timezone
from functools import lru_cache
import numpy as np

from coherent_bands import OUT,dense,fit,indices,relative
from multimode_load import SCALE
from subvisits import cheap_counts,HNU_DATA,HNU_IDLER

@lru_cache(None)
def antigroups(n):
    ix=indices(n).ravel(); order=np.argsort(ix,kind='stable')
    return order,np.r_[0,np.cumsum(np.bincount(ix))[:-1]]

def rhs(state,index,mask,order,start):
    d,a,e,b,p=state
    H=p[:,index]
    if isinstance(mask,tuple):
        left,right=mask
        K=H*right; H=H*left
        cross=a[:,:,None]*d[:,None,:].conj()*left.conj()+b[:,:,None]*e[:,None,:].conj()*right.conj()
    else:
        K=H*mask
        cross=a[:,:,None]*d[:,None,:].conj()+b[:,:,None]*e[:,None,:].conj()*mask.conj()
    dp=-np.add.reduceat(cross.reshape(len(p),-1)[:,order],start,axis=1)
    return (-np.einsum('bij,bi->bj',H.conj(),a),np.einsum('bij,bj->bi',H,d),
            -np.einsum('bij,bi->bj',K.conj(),b),np.einsum('bij,bj->bi',K,e),dp)

def rk(state,n,mask,count):
    ix=indices(n);order,start=antigroups(n)
    def rates(x):return rhs(x,ix,mask,order,start)
    def adv(x,dx,dt):return tuple(a+dt*b for a,b in zip(x,dx))
    dt=1/count
    for _ in range(count):
        a=rates(state);b=rates(adv(state,a,dt/2));c=rates(adv(state,b,dt/2));d=rates(adv(state,c,dt))
        state=tuple(z+dt*(i+2*j+2*k+l)/6 for z,i,j,k,l in zip(state,a,b,c,d))
    return state

def optics(h,s,k,x,f,conj=True,peer_scale=1.,mismatch=0.,phase=0.,input_phase=0.,refine=1):
    n=len(x.T);rng=np.random.default_rng(1921+n)
    d=x.astype(complex)*SCALE*np.sqrt(f);a=np.zeros_like(d);e=np.zeros_like(d)
    b=peer_scale*(d.conj() if conj else d.copy())*np.exp(1j*input_phase)
    # Mode-overlap mismatch varies by individual q/idler pairs; the reciprocal
    # field and pump equations use the same complex coefficients.
    mask=1+mismatch*rng.normal(size=(n,n))
    mode=1.;imprint=0.;signal=0.;pump=0.;mr=0.;sym=0.;t=0.
    for coeff,visits in zip(h,k):
        shape=coeff/visits;ideal=float(np.vdot(shape,shape).real);p=np.broadcast_to(shape,(len(d),len(shape))).astype(complex).copy()
        steps=max(2,int(np.ceil(14*np.linalg.norm(shape[indices(n)],2))))
        for j in range(visits):
            if j==0:p[:]=shape;pump+=ideal
            else:
                photons=np.sum(abs(p)**2,axis=1)
                pump+=np.mean(np.maximum(ideal-photons*10**(-.8/10),0.))
                p*=np.sqrt(ideal/photons)[:,None]
            qr=np.sum(abs(d)**2+abs(a)**2+abs(e)**2+abs(b)**2,axis=1)
            pr=np.sum(abs(p)**2,axis=1)+np.sum(abs(a)**2+abs(b)**2,axis=1)
            d,a,e,b,p=rk((d,a,e,b,p),n,mask,steps*refine)
            nq=np.sum(abs(d)**2+abs(e)**2,axis=1);na=np.sum(abs(a)**2+abs(b)**2,axis=1);np_=np.sum(abs(p)**2,axis=1)
            mr=max(mr,float(np.max(abs(nq+na-qr)/qr)),float(np.max(abs(np_+na-pr)/pr)))
            mode=min(mode,float(np.min(abs(p@shape.conj())**2/(ideal*np_))))
            imprint=max(imprint,float(np.max(np.linalg.norm(p-shape,axis=1)/np.sqrt(ideal))))
            sym=max(sym,float(np.linalg.norm(e+a.conj())/np.linalg.norm(x*SCALE*np.sqrt(f))),
                    float(np.linalg.norm(b-d.conj())/np.linalg.norm(x*SCALE*np.sqrt(f))))
            signal+=np.mean(nq*HNU_DATA+na*HNU_IDLER)/SCALE**2*60000*(1-10**(-.5/10))/.121/n**2
            dphase=np.exp(1j*phase*(-1)**t)
            # Carrier errors here are common applied to both idler rails.
            a*=dphase;b*=dphase;t+=1
    y=d/SCALE/np.sqrt(f)*s
    finalgain=s*s/f
    terminal=60000*HNU_DATA*np.mean(np.sum(abs(y)**2,axis=1))*(1-1/finalgain)/(.121*n*n)
    var=(finalgain*((10**(.5/10)-1)*sum(k)+1)-1)/60000
    return y,dict(worst_mode_fidelity=mode,maximum_pump_vector_error=imprint,maximum_companion_symmetry_error=sym,
                  invariant_error=mr,pump_fj_mac=pump*1000/(.032*.25*n*n),two_pair_inline_gain_fj_mac=signal,
                  terminal_fj_mac=terminal,terminal_gain_db=10*np.log10(finalgain),complex_noise_variance=var)

def run(seq,parent,conj):
    allrows=[]
    for n in (8,16,24,32):
        rng=np.random.default_rng(82661+n)
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(5,n))
        if conj:x=np.exp(1j*rng.uniform(-np.pi,np.pi,x.shape))*x
        mats=dense(n,261126)
        target=x@mats[0].T@mats[1].T
        p=[]
        for i,w in enumerate(mats):
            h,s,_=fit(w,n,19017+n*97+i,training='unitary',maxiter=450)
            p.append((h,s,cheap_counts(h,n,s,'even',True)))
        for f,sub in ((.5,.5),(.5,1.),(.125,.5)):
            for label,kw in [('matched',{}),('sibling_amp_1pct',dict(peer_scale=1.01)),('mismatched_coupling_1pct',dict(mismatch=.01)),
                             ('sibling_phase_3deg',dict(input_phase=np.pi/60)),('echo_phase_0.005',dict(phase=.005)),
                             ('joint',dict(peer_scale=1.01,mismatch=.01,phase=.005))]:
                y=x;reports=[]
                for h,s,k0 in p:
                    k=np.maximum(2,(2*np.rint(k0*sub/2)).astype(int))
                    y,res=optics(h,s,k,y,f,conj=conj,**kw)
                    res['visits']=int(k.sum());reports.append(res)
                # Real companion uses a single fixed central-tooth SFG flip and
                # a static frequency-reversal router. Conjugate option has a
                # separate FWM or pumped phase conjugator, explicitly unpriced.
                fixed_optical_pj=(np.pi/2)**2/.032
                prep=1000*fixed_optical_pj/.25/n**2 if not conj else None
                prep_sh=prep*(1-.99*10**(-.8/10)) if prep else None
                sigma=reports[1]['complex_noise_variance']+np.sum(mats[1]**2)/n*reports[0]['complex_noise_variance']
                deterministic=relative(y,target); relative_noise=np.sqrt(sigma/np.mean(abs(target)**2))
                partial=np.mean([r['pump_fj_mac']+r['two_pair_inline_gain_fj_mac']+r['terminal_fj_mac'] for r in reports])
                allrows.append(dict(width=n,pump_teeth=2*n-1,internal_power_each=f,subdivision_ratio=sub,stress=label,systematic_pair=deterministic,
                                    native_complex_noise=relative_noise,rss_pair=np.hypot(deterministic,relative_noise),two_pair_core_fj_mac=partial,
                                    cold_prep_pump_fj_mac=prep,steady_fixed_prep_pump_optimistic=prep_sh,stages=reports))
        print(seq,n,flush=True)
    data=dict(sequence=seq,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent=parent,
        name=("Conjugate companion color pair cancels loaded SFG backaction on the entire complex input space" if conj else
            "Reciprocal real-input compensation with two optical mode pairs sharing one physical comb pump"),
        construction="Run independent diagonal pair couplings A and B simultaneously into the SAME pump in ONE multimode guide. Start A=(sqrt(f)x,0) and B=(0,sqrt(f)x*) on two independently phase-matched data/idler modes. A reciprocal symmetric real H preserves B=(−a*,q*) if A=(q,a). For every physical pump tooth, its two loaded three-wave derivatives sum to −Σ_(i+j=k)(conj(q_j)a_i − a_j conj(q_i))=0 exactly; swap i and j in the second summand. This addresses shape, power and phase of each finite pump, not only total energy. The expected pump rotation never changes in the matched ideal model, although each ordinary channel individually depletes or amplifies it. Extract the A data field, terminate B and both idlers and restore fixed external scale. A single source still supplies the entire real-W full matrix at every width.",
        hypothesis="Using a conjugated optical partner occupying the reciprocal color modes can eliminate the nonlinear pump imprint which broke the cheap repeated weak-Hankel schedule, allowing real within-mask pump recirculation.",
        falsifier="Integrate all four N-mode field arrays and all 2N−1 independent pump teeth; the solver does not impose compensation. Compare the native pair of independent W, all returned pump vectors and Manley–Rowe invariants with 1% random pair coupling asymmetry, reference amplitude offset, relative phase, and intercolor phase drift. For real-only launch, the native signed field must remain real up to errors; the complex case explicitly requires a phase conjugator.",
        assumptions=("Full-complex case uses an input conjugating frequency mapper to make B. At center f_p=2f_s, degenerate FWM phase conjugation 2f_p−f_s reaches exactly the SFG idler f_s+f_p on the reversed adjacent-tooth order, permitting one extra central address within the original pump grid. This retunes the historical 860nm nonlinear coefficient to 770nm; no equal efficiency assumed for actual device, and conjugator energy, excess noise and gain are OPEN. " if conj else
                "Signed-real input and initially real coefficients allow x*=x. A passive reversal permutation on half the native packet followed by fixed central-pump SFG at pi/2 makes the correctly ordered companion. Preparer needs one extra SFG guide and N static reversal channels. We price its cold single-tone pump at .032/pJ and 25% wall; an optimistic steady adjacent-input return scenario is separate from cold accounting. Preparation division and signal restoration, usable phase matching with two identically coupled orthogonal pairs, fixed pump backaction and broadband loss remain open. ")+
                "One shared live weight pulse is reused locally with scalar full-energy replenishment at .8dB return; no mode projection on the main pump. Both colors in both pairs have 0.5dB inline equal loss with independent ideal 12.1% wall noiseless power restoration and a quantum-limited lower proxy for A noise. Report complex-RMS ASE proxy. Noise injected in B can perturb the real pump and return into A under finite loading; untested here. Estimate is partial, assumes no unintended cross-polarization terms. No repeated-column credit on the varying masks.",
        rows=allrows)
    (OUT/f'proposal-{seq:03}.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],bool(int(sys.argv[3])))
