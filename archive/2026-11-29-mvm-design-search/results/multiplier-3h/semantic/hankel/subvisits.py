"""Pulse subdivision, matched-color signal replacement, and differential phase echo."""
import sys,json
from datetime import datetime,timezone
from math import ceil,sqrt
import numpy as np
from coherent_bands import OUT, dense, fit, layers, relative

WAVE_DATA=1.54e-6; WAVE_PUMP=.86e-6
HNU_DATA=6.62607015e-34*299792458/WAVE_DATA*1e15
HNU_IDLER=HNU_DATA*(1+WAVE_DATA/WAVE_PUMP)

def cheap_counts(h,n,scale,sequence,shared,noise_limit=.1):
    A=np.sum(h*h,axis=1)*1000/(.25*.032*n*n)
    # Initial integer allocation uses the mean signal photon energy of the two colors.
    # Energy of the chosen programs is evaluated with the actual per-visit field split.
    C=(1-10**(-.5/10))/.121*60000*(HNU_DATA+HNU_IDLER)/(2*n)
    k=np.arange(1,257)
    if sequence=="even":k=np.r_[1,k[1::2]]
    r=.99*10**(-.8/10) if shared else 0.
    curve=A[:,None]*((1-r)/k+r/k**2)+C*k
    # Enforce an amplifier-only quadrature noise budget at full terminal scale.
    cap=int((noise_limit**2*2*60000/scale**2-(1-1/scale**2))/(10**(.5/10)-1))
    chosen=k[np.argmin(curve,axis=1)]
    if chosen.sum()>cap>0:
        lo,hi=0.,float(np.max(A))
        for _ in range(40):
            lag=(lo+hi)/2
            cur=k[np.argmin(curve+lag*k,axis=1)]
            if cur.sum()>cap:lo=lag
            else:hi=lag
        chosen=k[np.argmin(curve+hi*k,axis=1)]
    return chosen

def propagate(h,scale,counts,*,delta=0.,scheme="none",pump_bits=0):
    n=h.shape[1]//2+1
    coeff=h/counts[:,None]
    if pump_bits:
        step=np.max(abs(coeff))/(2**(pump_bits-1)-1)
        coeff=np.round(coeff/step)*step
    _,_,ops=layers(coeff)
    q=np.eye(n,dtype=complex);p=np.zeros_like(q);cost=0.;visit=0
    for k,op in zip(counts,ops):
        c=op.real;s=op.imag
        for j in range(k):
            q,p=c@q-s@p,s@q+c@p
            cost+=60000*(HNU_DATA*np.sum(abs(q)**2)+HNU_IDLER*np.sum(abs(p)**2))*(1-10**(-.5/10))/.121/n**2
            if scheme=="toggle":
                phi=delta*(-1)**visit
            elif scheme=="sym":
                # Even-length pulse blocks with a centered first/last half-delay
                # implement a toggling pattern with zero first moment.
                phi=delta*(1,-1,-1,1)[visit%4]
            else:phi=delta
            p*=np.exp(1j*phi);visit+=1
    return q*scale,float(cost)

def power(h,scale,k,n,wall_signal,shared,columns=1,gap=1):
    t=.99*10**(-.8/10) if shared else 0.
    tc=.99*10**(-.8*gap/10)
    a=np.sum(h*h,axis=1)*1000/(.032*.25*n*n)
    pump=float(np.sum(a/k**2*(1+(columns-1)*(1-tc)+columns*(k-1)*(1-t))/columns))
    final=60000*HNU_DATA*(1-1/scale**2)/(.121*n)
    return dict(pump=pump,inline_signal=wall_signal,terminal=final,total=pump+wall_signal+final)

def run(number,parent,shared,scheme):
    rows=[]
    for n in (4,8,12,16,24):
        wv=dense(n,261126)
        for depth in (n//2+1,n):
            controls=[]
            for j,w in enumerate(wv):
                h,s,_=fit(w,depth,19017+n*97+j,training="unitary",maxiter=450)
                k=cheap_counts(h,n,s,"even" if scheme!="none" else "all",shared)
                A,cost=propagate(h,s,k)
                controls.append((h,s,k,A,cost))
            h,s,k,A,cost=controls[0]; b,z,bk,B,_=controls[1]
            stress={}
            for phi,bits in [(0,0),(.02,0),(.005,8),(.002,8),(.01,10)]:
                M,_=propagate(h,s,k,delta=phi,scheme=scheme,pump_bits=bits)
                Q,_=propagate(b,z,bk,delta=phi,scheme=scheme,pump_bits=bits)
                stress[f"{phi}_rad_{bits}_bits"]=dict(single=relative(M,wv[0]),two_stage=relative(Q@M,wv[1]@wv[0]))
            rows.append(dict(width=n,depth=depth,base_pump_teeth=2*n-1,subvisits=k.tolist(),visits=int(k.sum()),
                             noise_bound=s*sqrt(((10**(.5/10)-1)*sum(k)+(1-1/s**2))/(2*60000)),
                             conditional_noninterleaved_guides_1gvec_s=ceil(.32*int(sum(k))),
                             partial_fresh=power(h,s,k,n,cost,shared),
                             partial_fixed17_short=power(h,s,k,n,cost,shared,17),
                             partial_fixed17_long=power(h,s,k,n,cost,shared,17,4360),
                             stress=stress))
    label=("Split mixed-band Hankel rotations into energy-allocated weak pulse visits" if not shared else
           ("Recycle identical pump within each weighted rotation, even for one changing matrix" if scheme=="none" else
            "Exchange differential delay paths to echo out residual inter-band phase"))
    out=dict(sequence=number,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent=parent,name=label,
             hypothesis="For any Hankel generator H, k copies of exp(iH/k) equal exp(iH), reducing fresh pump at fixed integrated rotation while increasing restoration loss. Local pump residence is possible within the identical subvisits of a fresh matrix. Deterministic alternation can suppress quasi-static inter-band phase errors.",
             construction="Use the learned two-band Hankel trajectory; choose integer counts per mask with a Lagrange multiplier for amplifier noise budget, then propagate exact relative color populations for each subvisit. Scheme "+scheme+" with within-factor pump storage "+str(shared)+".",
             falsifier="Differential phase is applied between every subvisit, then full independent two-stage field is tested, including global 8-/10-bit pump quantization. Echo requires a physical polarity reversal of differential route error. No credit against uncorrelated phase, filter leakage, pump depletion, or noise without testing.",
             assumptions="Fresh columns use one cold launch for each distinct mask, 0.8 dB return plus 1% pump-mode loss when reusing it inside a rotation. Fixed 17-column cases assume one appropriately synchronized store for every mask; alternate long schedule costs 4360 short-loop trips between calls. 4x .008/pJ, wall source efficiency 25%. Inline gain replaces equal 0.5 dB loss each subvisit, with actual 1540nm data and its 860nm-pumped SFG idler photon energy, at an assumed 12.1% wall efficiency at BOTH colors. Terminal native unity restored. Noise figure quantum limited, no physical gain bandwidth, control, source timing, screening of spurious idlers or amplifier saturation verified.",
             rows=rows)
    (OUT/f'proposal-{number:03}.json').write_text(json.dumps(out,indent=2)+'\n')
    for x in rows:
        if x['width']==16:print(x['width'],x['depth'],x['visits'],x['partial_fresh']['total'],x['stress'])
if __name__=="__main__":run(int(sys.argv[1]),sys.argv[2],bool(int(sys.argv[3])),sys.argv[4])
