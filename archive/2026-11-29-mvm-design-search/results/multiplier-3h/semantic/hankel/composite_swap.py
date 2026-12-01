"""Optimize broadband full swaps using equal-energy recirculations of the same comb."""
import json
from datetime import datetime,timezone
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from flat_swap import OUT,geometry,program,pump_incidence,couple,fit,dense,relative
from subvisits import HNU_DATA,HNU_IDLER

def reference(phases,eps):
    c=np.cos(np.pi/2*(1+eps));s=np.sin(np.pi/2*(1+eps))
    q=np.ones(len(c),complex);a=np.zeros_like(q)
    for phase in phases:
        t=np.exp(1j*phase)
        q,a=c*q-s*t.conjugate()*a,s*t*q+c*a
    return np.r_[q.real,q.imag,(a-1).real,(a-1).imag]

def expand(v):
    length=len(v)+1
    return np.r_[v,np.pi*(length//2)-np.dot(v,(-1.)**np.arange(len(v)))]

@lru_cache(None)
def design(length):
    if length==1:return np.zeros(1)
    rng=np.random.default_rng(725+length)
    eps=np.linspace(-.18,.18,17)
    fits=[]
    for _ in range(12):
        x=rng.uniform(-np.pi,np.pi,length-1)
        sol=least_squares(lambda z:reference(expand(z),eps),x,max_nfev=550,gtol=1e-12,xtol=1e-13)
        fits.append((np.linalg.norm(sol.fun),expand(sol.x)))
    return min(fits,key=lambda z:z[0])[1]%(2*np.pi)

def native(ph,scale,phasecode,bits=0,offset=0.,offband=0.,drift=0.,per_phase_rms=0.,seed=0):
    n=ph.shape[1];_,D,S,J=geometry(n);pumps=program(ph)
    if bits:
        step=max(max(abs(h.real).max(),abs(h.imag).max()) for h in pumps)/(2**(bits-1)-1)
        pumps=[(np.rint(h.real/step)+1j*np.rint(h.imag/step))*step for h in pumps]
    rng=np.random.default_rng(seed)
    q,a=couple(S.astype(complex),np.zeros_like(S),J*np.pi/4)
    for H in pumps:
        for phase in phasecode:
            h=H*np.exp(1j*(phase+per_phase_rms*rng.normal()))*(1+offset)
            if offband:
                ext=3;loc=np.arange(-ext,n+ext);ix=loc[:,None]+loc
                tap=np.r_[h[0,:],h[-1,1:]]; mask=np.where((loc>=0)&(loc<n),1.,offband)
                h=np.where((ix>=0)&(ix<2*n-1),tap[ix.clip(0,2*n-2)],0.)*np.outer(mask,mask)
                qq,aa=couple(np.pad(q,((ext,ext),(0,0))),np.pad(a,((ext,ext),(0,0))),h)
                q,a=qq[ext:ext+n],aa[ext:ext+n]
            else:q,a=couple(q,a,h)
            # Constant shared carrier phase is removed by the common reference at
            # extraction; differential phase remains inside all composite pulses.
            q*=np.exp(-.5j*drift);a*=np.exp(.5j*drift)
        q*=D[:,None];a*=D.conj()[:,None]
    q,a=couple(q,a,-J*np.pi/4)
    return scale*(-1)**(len(ph)//2)*S.conj().T@q

def run():
    data=[]
    for n in (8,16,24):
        w,z=dense(n,261126);depth=n+2
        v,s,_=fit(w,depth,3742+n);g,t,_=fit(z,depth,2742+n)
        for length in (1,3,5,7):
            phases=design(length)
            stress={}
            for tag,kw in [('ideal',{}),('amp_3pct',{'offset':.03}),('amp_10pct',{'offset':.1}),
                  ('amp_8pct_bits8',{'offset':.08,'bits':8}),('amp_8pct_bits10',{'offset':.08,'bits':10}),
                  ('amp_8pct_drift',{'offset':.08,'drift':.01}),('amp_8pct_ref_phase_jitter',{'offset':.08,'per_phase_rms':.003}),
                  ('outer_0.1',{'offband':.1})]:
                A=native(v,s,phases,seed=85,**kw);B=native(g,t,phases,seed=54,**kw)
                stress[tag]=dict(single=relative(A,w),pair=relative(B@A,z@w))
            fixed=2*(np.pi/4)**2
            variable=sum(pump_incidence(H) for H in program(v))
            fac=1000/(.032*.25*n*n); ret=.99*10**(-.8/10)
            cold=fac*(fixed+variable*length)
            same=fac*(fixed+variable*(1+(length-1)*(1-ret)))
            warm17=same-fac*(fixed+variable)*ret*16/17
            visits=length*depth+2
            amp=visits*(1-10**(-.5/10))*60000*(HNU_DATA+HNU_IDLER)/2/(n*.121)
            terminal=(1-1/s**2)*60000*HNU_DATA/(.121*n)
            basis=2*(1-10**(-.9/10))*60000*HNU_DATA/(n*.121)
            data.append(dict(width=n,pump_teeth=2*n-1,depth=depth,visits=visits,phasecode=phases.tolist(),
               useful_macs_per_visit=n*n/visits,noninterleaved_guides_at_1gvec_s=int(np.ceil(.32*visits)),
               unit_all_fresh_pump_fj_mac=cold,fresh_W_within_mask_reuse_fj_mac=same,
               conditional_fixed_W17_adjacent_pump_fj_mac=warm17,conditional_fixed_W17_long_pump_fj_mac=same,
               inline_gain_proxy=amp,terminal=terminal,basis_loss=basis,fresh_W_partial=same+amp+terminal+basis,stress=stress))
    out=dict(sequence=18,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='015',
          name="Broadband Hankel color swaps from equal-area, scalar-phase-cycled recirculation of one pump comb",
          construction="The full-swap Hankel operator has unit singular values; its independent supermode pairs obey the same SU(2) rotation up to a mode basis. Replace each swap with an odd-length broadband composite sequence. All subvisits share one pump pulse energy and one weight waveform; use a referenced scalar phase modulator after every return. Optimize phases of 3, 5, 7 pulse words over ±18% pump area on a 2×2 system and impose the exact nominal target analytically. Transfer the resulting scalar word unchanged to all widths and matrices. Independent numerical implementation propagates the full finite-bin SFG and both rail populations.",
          hypothesis="A large common rotation uncertainty can be suppressed by a broadband scalar word while reusing a single supplied frequency shape. The energy trade is determined by return loss and required physical visits.",
          falsifier="Re-evaluate two dense programmed operators at 3%/10% errors, independent global tap quantization, coherent residual inter-band phase between every subvisit, random rephase jitter and three adjacent parasitic bins per edge. All-comb backaction is untested here.",
          assumptions="BB1 establishes the broader composite-pulse principle in NMR (https://eprints.gla.ac.uk/52429/); our equal-area phase words are independently numerically optimized for this optical path. 0.8 dB pump return, 99% conditional original-mode recovery, all first fills charged at fresh W, and independent 17-column short/long storage extremes. Source .032/pJ and 25% wall; .5dB/restored visit at both colors with estimated mean split, unpriced composite word phase shift, timing, spectral confinement, precision electronics and gain bias. Optical loss/GVD and loaded quantum backaction remain independent qualification tests.",rows=data)
    (OUT/'proposal-018.json').write_text(json.dumps(out,indent=2)+'\n')
    for p in data:
        if p['width']==16:print(len(p['phasecode']),p['stress']['amp_10pct']['pair'],p['stress']['amp_8pct_bits8']['pair'],p['fresh_W_partial'])
if __name__=='__main__':run()
