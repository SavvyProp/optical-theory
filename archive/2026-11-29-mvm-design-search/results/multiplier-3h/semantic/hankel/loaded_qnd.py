"""All finite difference and sum pumps interact with the full retained frequencies during QND accumulation."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from hankel_qnd import programs,plan
from subvisits import HNU_DATA,HNU_IDLER
HG=(HNU_IDLER-HNU_DATA)*1e-3;HS=(HNU_IDLER+HNU_DATA)*1e-3;RHO=HS/HG

def mix(q,b,g,h,dm,pm,bm,hm,ng,offset,ratio,steps):
    # q,b,pumps are real for this optical signed-X experiment. With coherent
    # carrier phase error the analogous complex equations must be used.
    N=q.shape[1];n=(ng+1)//2
    def rhs(v):
        q,b,g,h=v;G=g[:,dm]*bm;H=h[:,pm]*hm*ratio
        dq=np.einsum('baj,ba->bj',H-G,b);db=np.einsum('baj,bj->ba',H+G,q)
        dg=-np.stack([np.correlate(s,d,'full')[N-n:N+n-1] for s,d in zip(b,q)])
        dh=-RHO*ratio*np.stack([np.convolve(s,d)[2*offset:2*offset+ng] for s,d in zip(b,q)])
        return dq,db,dg,dh
    def adv(v,d,a):return tuple(x+s*a for x,s in zip(v,d))
    st=(q,b,g,h);dt=1/steps
    for _ in range(steps):
        a=rhs(st);c=rhs(adv(st,a,dt/2));d=rhs(adv(st,c,dt/2));e=rhs(adv(st,d,dt))
        st=tuple(x+dt*(u+2*v+2*w+y)/6 for x,u,v,w,y in zip(st,a,c,d,e))
    return st

def stage(w,X,setting,refine=1):
    n=len(w);k,raw,ratio,bits,f,stiff,returning=setting;T,H,D=programs(w,bits);m=len(D);M=n+2*raw;J=np.arange(-raw,n+raw);ii=J[:,None];jj=J[None,:]
    ix=ii-jj+n-1;iy=ii+jj;bm=(ix>=0)&(ix<2*n-1);hm=(iy>=0)&(iy<2*n-1);dm=ix.clip(0,2*n-2);pm=iy.clip(0,2*n-2)
    beta=.032/stiff;scale=np.sqrt(60000*HG*beta);q=np.pad(X,((0,0),(raw,raw)))*scale*np.sqrt(f);a=np.zeros_like(q)
    seq=plan(m,k,'cycle','gray');power=0.;gain=0.;maxmr=0.;gg=0.;hh=0.;extra=0.;mem={};Tpath=10**(-.5/10);RR=.99*10**(-.8/10)
    for index,dt in seq:
        ts=T[index]*dt;hs=H[index]*dt;EG=np.sum(ts**2);EH=np.sum(hs**2)
        if returning and index in mem:
            g,h=mem[index];G=(g*g).sum(1);S=(h*h).sum(1);power+=np.mean(np.maximum(0.,EG-RR*G)+np.maximum(0.,EH-RR*S))
            g*=np.sqrt(EG/np.maximum(G,1e-25))[:,None];h*=np.sqrt(EH/np.maximum(S,1e-25))[:,None]
        else:
            g=ts[None,:].repeat(len(q),0);h=hs[None,:].repeat(len(q),0);power+=EG+EH
        mask=np.ones(M);mask[raw:raw+n]=D[index];q*=mask
        def inv(q,a,g,h):return (a*a).sum(1)+(g*g).sum(1)+(h*h).sum(1)/RHO,(q*q).sum(1)-(g*g).sum(1)+(h*h).sum(1)/RHO
        v,z=inv(q,a,g,h);q,a,g,h=mix(q,a,g,h,dm,pm,bm,hm,2*n-1,raw,ratio,3*refine)
        w1,z1=inv(q,a,g,h);maxmr=max(maxmr,float(np.max((abs(v-w1)+abs(z-z1))/(abs(v)+abs(z)+1e-15))))
        q*=mask;mem[index]=(g,h)
        gg=max(gg,float(np.max(np.linalg.norm(g-ts,axis=1)/np.sqrt(max(EG,1e-20)))));hh=max(hh,float(np.max(np.linalg.norm(h-hs,axis=1)/np.sqrt(max(EH,1e-20)))))
        gain+=60000*(1-Tpath)/.121/n**2/scale**2*np.mean(np.sum(q*q,axis=1)*HNU_DATA+np.sum(a*a,axis=1)*HNU_IDLER)
    Y=a[:,raw:raw+n]/scale/np.sqrt(f)
    term=np.mean(np.sum(Y*Y,axis=1))*60000*HNU_DATA*max(0.,1-f)/(.121*n**2)
    fix=1000*(np.pi/2)**2/(.032*.25*n*n);ew=power*1000/(beta*.25*n*n)
    return Y,dict(weight_pump=ew,active_gain=gain,terminal_gain=term,fixed_translator=fix,scoped_fj_mac=ew+gain+term+fix,
        difference_pump_vector_shift=gg,sum_pump_vector_shift=hh,photon_invariant_residual=maxmr,source_teeth=4*n-2,
        X_input_reuse_error=relative(q[:,raw:raw+n]/scale/np.sqrt(f),X),raw_per_band=M,passes=len(seq))

def main():
    rows=[]
    for n in (8,16,32,48,64,96,128):
        ws=dense(n,261126);rg=np.random.default_rng(601+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(4,n));tar=X@ws[0].T@ws[1].T
        sets=[(1,0,1.,0,1.,1.,False),(2,n//8,1.003,9,1.,1.,False),(2,n//8,1.003,9,.25,1.,True),
              (2,n//8,1.003,9,.10,1.,True),(2,n//8,1.003,9,.25,4.,True),(2,n//8,1.003,9,1.,16.,True),
              (1,n//8,1.003,9,.25,4.,False)]
        if n<=64:sets.extend([(2,n-1,1.003,9,.25,4.,True),(4,n//8,1.003,9,.25,4.,True)])
        for sett in sets:
            Z,A=stage(ws[0],X,sett);Y,B=stage(ws[1],Z,sett)
            if sett[1]==0 or n<=32:z2,_=stage(ws[0],X[:1],sett,2);diff=relative(Z[:1],z2)
            else:diff=None
            rows.append(dict(width=n,cycles=sett[0],guard_each_side=sett[1],sum_relative_amplitude=sett[2],bits=sett[3],internal_power=sett[4],pump_stiffness=sett[5],
                       return_same_bank=sett[6],single_field_error=relative(Z,X@ws[0].T),two_stage_loaded_error=relative(Y,tar),step_refinement=diff,
                       energy_fj_mac=(A['scoped_fj_mac']+B['scoped_fj_mac'])/2,stage_a=A,stage_b=B))
        print(n,flush=True)
    d=dict(sequence=56,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='049/055',
        name='Finite-pump backaction on every tooth in the full-width QND accumulator with independent signed optical matrices',
        construction='Retain both live signed data and accumulation registers, every difference pump and every sum pump under the full nonlinear equations. Difference pump dG_k/dz=−Σ_{i−j=k}q_j b_i; sum pump dH_k/dz=−(hν_sum/hν_diff)Σ_{i+j=k}q_j b_i in the common incident-angle normalization. Price each fresh cold mask or the actual remaining energy after full-sweep return loss and scalar-only amplitude restoration. An optional lower-coupling/stiffer source and an internal brightness attenuator, followed by paid terminal loss recovery, independently test waveform preservation.',
        hypothesis='When QND accumulation has already built a bright output field, the data×accumulator product drives a large data-dependent new pump even though each programmed tap is weak. Scalar recovered-energy fractions could therefore systematically understate the cost of preserving arbitrary dense signed weights.',
        falsifier='Full loaded propagation for arbitrary W and independent real x, two actual cascaded stages. Expand BOTH data and accumulator physical spectral guards, all difference/sum frequencies, realistic fixed 0.3% relative slope mismatch and 9-bit weights. Check two separate photon invariants, step refinement, original input X disturbance, actual per-tooth pump waveform shifts and paid energy.',
        assumptions='Real signed externally phase-locked mean fields; finite pump quantum noise is omitted here and 055 only models unloaded Gaussian gain noise. Multiplicative stiffness reduces both effective slopes; nominal .032/pJ is unverified in this unusual dual-process guide. Difference and sum photon energies reflect separate carriers with ν_acc=ν_native+ν_860nm. Fixed physical translator energy included but its finite field, route loss, main sign modulators and waveguide-selectivity control unpriced. A return bank is credited only to repeated sweeps within the same W and for the same programmed masks; inter-column reuse remains uncredited. Two-band support in source and strict raw guards remain constraints.',rows=rows)
    (OUT/'proposal-056.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
