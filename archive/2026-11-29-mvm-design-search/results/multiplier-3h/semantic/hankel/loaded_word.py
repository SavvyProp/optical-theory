"""Rectangular, full raw idler and restored-pump dynamics in a parallel Hankel sum."""
import json
from datetime import datetime,timezone
import numpy as np
from singular_word import word
from reflectors import OUT,dense,relative
from hankel_fourier_sum import compile_slots
from multimode_load import SCALE
from subvisits import HNU_DATA,HNU_IDLER

def evolve(st,ix,ma,mb,steps):
    def rhs(q,a,e,b,p):
        A=p[:,ix]*ma;B=p[:,ix]*mb
        dq=-np.einsum('klj,kl->kj',A.conj(),a);da=np.einsum('klj,kj->kl',A,q)
        # transpose near-adjoint orientation B has reverse dimensions
        de=-np.einsum('klj,kj->kl',B.conj(),b);db=np.einsum('klj,kl->kj',B,e)
        tot=ma[None,:,:]*a[:,:,None]*q[:,None,:].conj() + mb[None,:,:]*e[:,:,None].conj()*b[:,None,:]
        dp=np.stack([-np.diagonal(tot[:,:,::-1],offset=i,axis1=1,axis2=2).sum(axis=1) for i in range(0,-p.shape[1],-1)],axis=1)
        return dq,da,de,db,dp
    def add(st,ds,k):return tuple(x+k*y for x,y in zip(st,ds))
    t=1/steps
    for _ in range(steps):
        a=rhs(*st);b=rhs(*add(st,a,t/2));c=rhs(*add(st,b,t/2));d=rhs(*add(st,c,t));st=tuple(x+t*(y+2*z+2*w+v)/6 for x,y,z,w,v in zip(st,a,b,c,d))
    return st

def execute(W,x,y,L,rho,style,kind,mismatch,bits,refine=1):
    n=len(W);D,H=compile_slots(W,False);r=np.arange(-n+1,2*n-1);ii=r[:,None]+np.arange(n)
    ma=((ii>=0)&(ii<2*n-1)).astype(float);ix=ii.clip(0,2*n-2);mb=ma*(1+mismatch*np.random.default_rng(723+n).normal(size=ma.shape))
    norms=np.array([np.linalg.norm(h[np.add.outer(np.arange(n),np.arange(n))],2) for h in H])
    T=sum(norms);rho=float(rho);output=np.zeros((len(x),n),complex);other=np.zeros_like(output);pump_charge=0.;inline=0.;maxdist=0.;drift=0.
    phases,area=word(L,rho,style);square=np.vdot
    for d,h,s in zip(D,H,norms):
        t=np.sqrt(s/T); z=(x+1j*y)/np.sqrt(2) if kind=='paired' else x
        q=t*z*SCALE*d;a=np.zeros((len(x),len(r)),complex);e=a.copy();b=q.conj() if kind=='paired' else np.zeros_like(q)
        shape=area*h/s
        if bits:
            step=max(abs(shape.real).max(),abs(shape.imag).max())/(2**(bits-1)-1)
            shape=(np.rint(shape.real/step)+1j*np.rint(shape.imag/step))*step
        E=square(shape,shape).real
        p=shape[None,:].repeat(len(x),axis=0);prev=0.
        for j,ph in enumerate(phases):
            if j:
                obs=np.sum(abs(p)**2,axis=1)
                pump_charge+=np.mean(np.maximum(E-obs*10**(-.8/10),0))
                p*=np.sqrt(E/obs)[:,None]
            else:pump_charge+=E
            p*=np.exp(1j*(ph-prev));prev=ph
            p0=np.sum(abs(p)**2+0.,axis=1)+np.sum(abs(a)**2,axis=1)+np.sum(abs(b)**2,axis=1)
            q,a,e,b,p=evolve((q,a,e,b,p),ix,ma,mb,refine*max(6,int(np.ceil(22*area))))
            p1=np.sum(abs(p)**2,axis=1)+np.sum(abs(a)**2,axis=1)+np.sum(abs(b)**2,axis=1)
            drift=max(drift,float(np.max(abs(p1-p0)/(p0+1e-25))))
            maxdist=max(maxdist,float(np.max(np.linalg.norm(p-shape*np.exp(1j*ph),axis=1)/np.sqrt(E))))
            inline+=60000*(1-10**(-.5/10))/.121/n**2/SCALE**2*np.mean((abs(q)**2).sum(1)*HNU_DATA+(abs(a)**2).sum(1)*HNU_IDLER+(abs(e)**2).sum(1)*HNU_DATA+(abs(b)**2).sum(1)*HNU_IDLER)
        output+=t*a[:,n-1:2*n-1]/SCALE*T/rho
        if kind=='paired':other-=t*e[:,n-1:2*n-1]/SCALE*T/rho
    S=T/rho; div=2 if kind=='paired' else 1
    if kind=='paired':output,other=(output+other)/np.sqrt(2),-1j*(output-other)/np.sqrt(2)
    return output,other,dict(loaded_main_fj_mac=1000*pump_charge/(.032*.25*n*n*div),loaded_inline_fj_mac=inline/div,
        terminal_reference_fj_mac=60000*HNU_DATA*(1-1/S**2)/(.121*n),pump_distortion=maxdist,invariant_drift=drift,
        cold_pipelined_translation_fj_mac=1000*(np.pi/2)**2/(.032*.25*n*n*div),output_restore_field=S)

def main():
    rows=[]
    for n in (8,16,32):
        gen=np.random.default_rng(1184+n);x,y=gen.uniform(-np.sqrt(3),np.sqrt(3),(2,4,n));ws=dense(n,261126)
        for k,rho,style in [(1,.5,'equal'),(3,.5,'equal'),(5,.8,'optimized')]:
            for kind,mis,bits in [('single',0.,0),('paired',0.,0),('paired',.003,9)]:
                tar=[x@ws[0].T@ws[1].T];u,v,A=execute(ws[0],x,y,k,rho,style,kind,mis,bits);s,t,B=execute(ws[1],u,v,k,rho,style,kind,mis,bits)
                pred=[s]
                if kind=='paired':pred.append(t);tar.append(y@ws[0].T@ws[1].T)
                ua,_,_=execute(ws[0],x[:1],y[:1],k,rho,style,kind,mis,bits,2)
                err=relative(np.concatenate(pred),np.concatenate(tar))
                ledger=A['loaded_main_fj_mac']+A['loaded_inline_fj_mac']+A['terminal_reference_fj_mac']+A['cold_pipelined_translation_fj_mac']
                rows.append(dict(width=n,subvisits_per_hankel=k,rho=rho,word=style,kind=kind,mismatch_rms=mis,adc_pump_control_bits=bits,
                    loaded_real_column_count=len(pred),source_teeth=2*n-1,raw_idler_or_transpose_data_teeth=3*n-2,
                    pair_field_rms=err,refined_first_column_change=relative(u[:1],ua),A=A,B=B,scoped_cold_fj_mac=ledger))
            print(n,k,flush=True)
    d=dict(sequence=49,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='020/027/046',name='Adjoint-symmetric loaded full-Hankel sum on all raw frequencies and native dual-column extraction',
        construction='Use the N-slot archived arbitrary-W Fourier/Hankel sum and optimized strong conversion word of 046. Each spectral branch splits the two independently supplied real columns x,y into u=(x+iy)/sqrt(2) on native data and u* on reversed idler. The main channel is 3N−2 by N, with every physically generated idler retained until final collection; its mirror companion is N by 3N−2. Launch the second companion on its idler with the complex-conjugate Fourier input mask. For transposed coupling the finite pump derivative cancels simultaneously on each loaded tooth. Globally controlled pump phases in the strong-conversion word conserve this relation. After fan-in, downconvert the main idler and combine with the negative companion native data to return individual Wx,Wy on the original native port.',
        hypothesis='Adjoint compensation can stabilize the ordinary finite pump across strong-conversion correction words, including external idlers. Branch splitting reduces per-branch incident energy and may already moderate backaction without duplicating conjugate partners.',
        falsifier='Solve finite pump, data, idler and transpose-companion coupled equations including all raw frequencies. Carry actual post-loss-restored pump across subvisits. Probe both independently supplied dense cascaded W at three widths; compare ordinary single-column, matched two-column, and 0.3% RMS mode mismatch/9-bit controls. Include local Manley–Rowe drift and double step-resolution check.',
        assumptions='Uses same archive source, conversion efficiency and gain costs as 046. Terminal transfer T/rho must be restored and a final boundary converter must restore native frequencies. For equal two-column group steady streaming one loaded tone can upconvert a fresh and downconvert a prior group simultaneously, with initial and drain cost extra; price one cold converter per two useful columns. Optical Fourier masks, branch split and fan-in, storage, gain noise, chromatic phase matching, calibrated transposed companion and port leakage are conditional/unpriced here; reference amplifier noise proxy in 046. 3N−2 raw teeth in the auxiliary band of A and data band of B may widen physical support or overlap, unlike the 2N−1 programmed source teeth.',rows=rows)
    (OUT/'proposal-049.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
