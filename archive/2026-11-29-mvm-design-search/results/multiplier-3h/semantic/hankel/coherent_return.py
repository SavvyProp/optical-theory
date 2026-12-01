"""Partially replace all returned pump amplitudes through a coherently seeded passive coupler."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.linalg import hadamard
from reflectors import OUT,dense,relative
from resident_qnd import stage
from statistical_qnd import fit
from complex_qnd_calibration import propagate,cov
from folded_qnd import grid

def physical_program(w,pitch,f,rf,nseed):
    n=len(w);p,_=fit(w,(pitch,rf,f,1.,.8),2,nseed)
    rng=np.random.default_rng(nseed);m=1<<(n-1).bit_length();xs=hadamard(m)[:,:n].astype(float)*rng.choice([-1.,1.],n)
    y,_=propagate(p,xs,n,pitch,f,rf,2,.01,.03,quick=True)
    return p+.8*(w-y.T@xs/m)

def main():
    rows=[];R=.99*10**(-.8/10)
    for n,pitch in ((64,25.),(96,17.),(128,12.5)):
        ws=dense(n,261126);m=1<<(n-1).bit_length();rg=np.random.default_rng(59014+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(12,n))
        for f in ((.08,.14) if n!=128 else (.1,)):
            rf=.35;pp=[physical_program(w,pitch,f,rf,7732+n+j) for j,w in enumerate(ws)]
            for K,wseed,rseed in [(4,None,None),(8,None,None),(8,'matched',None),(8,'matched','matched'),(8,.65,'matched'),(8,.65,.65),(12,'matched','matched'),(12,.65,'matched')]:
                opt=rf*np.sqrt((1+(m*K-1)*(1-R))/((1+(m-1)*(1-R))*(1+(K-1)*(1-R))))
                Y,A=stage(pp[0],X[:K],pitch,f,opt,'power',2,.05,0.,98374+n,.32,wseed,rseed);Z,B=stage(pp[1],Y,pitch,f,opt,'power',2,.05,0.,35771+n,.32,wseed,rseed)
                aa,v1=cov(pp[0],n//8,f,.61);bb,v2=cov(pp[1],n//8,f,.61);op=bb@aa[:n];V=op@op.T/(4*60000)+bb@v1[:n,:n]@bb.T+v2
                target=X[:K]@ws[0].T@ws[1].T;e=relative(Z,target);std=np.sqrt(np.trace(V)/(n*np.mean(target**2)))
                rows.append(dict(width=n,grid=grid(n,pitch),input_columns=K,internal_power=f,fixed_ref_ratio=rf,program_seed_coupler_t=wseed,reference_seed_coupler_t=rseed,
                   returning_path_power=R,exact_nominal_fresh_seed_power_fraction=(None if wseed is None else ((1-(np.sqrt(R) if wseed=='matched' else wseed)*np.sqrt(R))**2/(1-(R if wseed=='matched' else wseed**2)))),
                   group_loaded_rms=e,undepleted_gain_noise=std,combined=np.hypot(e,std),group_cold_amortized_fj_mac=(A['total_fj_mac']+B['total_fj_mac'])/2,
                   per_column=(np.linalg.norm(Z-target,axis=1)/np.linalg.norm(target,axis=1)).tolist(),stages=[A,B]))
            print(n,f,flush=True);save(rows,False)
    save(rows,True)
def save(rows,done):
    d=dict(sequence=71,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='036/066/069',
       name='Coherently seed the returned shaped comb through an impedance-matched passive coupler over actual independent matrix columns',
       construction='Let R be round-trip pulse power transmission and t the passive coupler field transmission. Inject a phase-referenced aliquot u p₀ of the actual supplied weight comb into the spare port, u=(1−t√R)/√(1−t²). The next program is t√R p_out+(1−t√R)p₀. At t=√R, nominal seed energy is exactly (1−R)||p₀||², the path-loss top-up of an unchanged pulse, AND prior complex waveform errors decay by R on each return. No per-tooth monitor or arbitrary projector is necessary. Data-dependent net depletion can still cause a bias; the actual equation is used instead of granting an exact p₀ reset. The same idea can phase-reference both fixed scalar pumps. Stronger deliberate seed injection trades energy for faster forgetting of an earlier column.',
       hypothesis='Amplitude-only pump restoration carries spectral phase/shape errors into future columns. A passive coherent injection port can repair some of that shape for the same ideal return-loss cost and make reference gain less sensitive to phase drift.',
       falsifier='K=4/8/12 distinct signed vectors on a factor-major storage queue, two independent arbitrary dense W, no inter-matrix reuse and all groups pay cold fill. Compare regular scalar return, matched seed, stronger seed and separately seeded fixed references. Physically propagate six broadband loaded complex fields including Kerr in sign-managed sections and evaluate all actual output columns and true optical injection energy. Train one fresh complex correction per W against a full physical forward simulation, independently of the held-out vectors.',
       assumptions='A master source with the same correctly phased shaped optical mode must provide a small fresh aliquot on every reused column. Its entire injected energy is charged at 25% wall, while fixed references use 40%; source/driver phase coherence/control power is unpriced. Two extra passive injection ports for the references or one per rail basis, plus the patterned guide and three stored signal rails. Unused coupler port power is not credited. Simulated selective manifold and opposite-χ³ sections remain conditional; the unavoidable quartet and its two-guide isolation are separately tested in 067/069. No unconditional reuse credit or claim of a physically proven sub-10 system.',rows=rows)
    x=OUT/'proposal-071.tmp';x.write_text(json.dumps(d,indent=2)+'\n');x.replace(OUT/'proposal-071.json')
if __name__=='__main__':main()
