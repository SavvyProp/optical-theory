"""Digitize the independent Fourier phases of an orthogonal-row Hankel pump."""
import json
from datetime import datetime,timezone
import numpy as np
from block_hankel import OUT,dense,relative,parts,sets,compile_w,physical

def native_obj(ph,w,s,g,chosen):
    m=ph.shape[1];n=m//2;F,B,_=parts(m,chosen);acc=np.eye(m,dtype=complex)
    for v in ph:
        d=np.exp(1j*v);acc=(d.conj()[:,None]*B*d[None,:])@acc
    return (F.conj().T@acc@F)[:n,:n]*s*np.exp(-1j*g)

def round_code(ph,w,s,g,chosen,bits,passes):
    step=2*np.pi/(2**bits);p=np.rint(ph/step)*step;L,m=p.shape
    n=m//2;F,B,_=parts(m,chosen)
    def mat(row):
        d=np.exp(1j*row);return d.conj()[:,None]*B*d[None,:]
    left=F[:,:n].conj().T*s*np.exp(-1j*g);right0=F[:,:n]
    changed=0
    for sweep in range(passes):
        mats=[mat(row) for row in p]
        suffix=[None]*(L+1);suffix[L]=left
        for j in reversed(range(L)):suffix[j]=suffix[j+1]@mats[j]
        pre=right0.copy()
        for i in range(L):
            op=mats[i];post=suffix[i+1]
            A=post@op@pre
            for j in np.random.default_rng(9862+i+sweep).permutation(m):
                best=np.linalg.norm(A-w)**2;bestop=None
                # Changing one phase preserves unit singular values exactly.
                for direction in (-1,1):
                    d=np.exp(1j*direction*step)
                    col=op[:,j].copy()*(d-1);row=op[j,:].copy()*(d.conjugate()-1)
                    col[j]=row[j]=0.
                    DA=np.outer(post@col,pre[j])+np.outer(post[:,j],row@pre)
                    trial=np.linalg.norm(A+DA-w)**2
                    if trial<best-1e-15:best=trial;bestop=(direction,DA,col,row)
                if bestop:
                    direction,DA,col,row=bestop;A+=DA;op[:,j]+=col;op[j,:]+=row;p[i,j]+=direction*step;changed+=1
            pre=op@pre
    return p,changed

def main():
    rows=[]
    for n in (4,8,12,16):
        m=2*n;ws=dense(n,261126)
        for mode in ('one','half_minus','irregular'):
            chosen=sets(m,mode);L=2*m
            pg=[compile_w(w,chosen,L,7254+n*43+j)[:3] for j,w in enumerate(ws)]
            for bits in (5,6,8):
                for sweeps in (0,2):
                    controls=[round_code(ph,w,s,g,chosen,bits,sweeps) for (ph,s,g),w in zip(pg,ws)]
                    A,pump=physical(controls[0][0],pg[0][1],pg[0][2],chosen)
                    C,_=physical(controls[1][0],pg[1][1],pg[1][2],chosen)
                    np.testing.assert_allclose(A,native_obj(controls[0][0],ws[0],pg[0][1],pg[0][2],chosen),atol=2e-11)
                    rows.append(dict(width=n,internal_width=m,rank=len(chosen),subset=mode,depth=L,
                         independently_coded_phase_modes=m,physical_injected_pump_teeth=2*m-1,phase_bits=bits,discrete_refit_sweeps=sweeps,
                         changed_steps=[z[1] for z in controls],single_error=relative(A,ws[0]),pair_error=relative(C@A,ws[1]@ws[0]),
                         fresh_pump_fj_mac=pump,phase_slot_ps_at25GHz=40/m))
        print(n,flush=True)
    out=dict(sequence=45,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='043',
       name="Synthesize orthogonal-row Hankel pumps from quantized phase-only controls before a fixed optical Fourier encoder",
       construction="Drive M equal-amplitude controls exp(i phi_l), apply a fixed DFT to obtain the coherent M cyclic pump coefficients and a fixed spectral duplication to provide all 2M−1 nonwrapped physical taps. Digitizing phi rather than global real/imaginary values of h preserves unit singular values exactly. Optional discrete coordinate descent computes exact rank-two native operator changes for plus/minus one phase quantum, and chooses only W-dependent reductions in the retained endpoint error.",
       hypothesis="A physically structure-preserving pump source can improve high-rank Hankel precision at the same numerical bit depth, while exposing the added source/DFT Fourier-routing parts that raw IQ coding avoids.",
       falsifier="Reconstruct each optimized operator independently from its SFG Hankel rows and SVD, verify it against the Fourier phase formula, and compare 5/6/8-bit direct rounding with two actual discrete optimization sweeps. Retain two separate dense targets and their native cascade.",
       assumptions="IQ and phase-bit depths represent different source interfaces. A static optical DFT plus spectral duplication has nonzero insertion/control and potentially O(M log M) fixed interferometric couplers; an equal-amplitude temporal pulse-train source instead requires 40/M ps phase slots at 25GHz, which may be infeasible. Actual phase drift, pulse shape, gain and finite pump effects remain open; fresh main pump-only slope .032/pJ and source 25% wall as in 043, with both physical copies of wrapped taps counted. No cross-column reuse credit.",rows=rows)
    (OUT/'proposal-045.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
