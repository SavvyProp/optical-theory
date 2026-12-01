"""Conditional energy lower bounds for the simultaneous two-color Hankel path."""
import json
from datetime import datetime,timezone
import numpy as np
from coherent_bands import OUT,dense,prepare_target
from subvisits import HNU_DATA

def run():
    rows=[]
    for n in (8,16,24,32,48,64,128,256):
        for seed in (261126,26112605,26112632,26112648):
            w,_=dense(n,seed)
            for headroom in (1.01,1.15):
                target,s=prepare_target(w,headroom)
                sym=(w+w.T)/(2*s)
                dist=np.sum(np.arccos(np.clip(np.linalg.eigvalsh(sym),-1,1))**2)
                # A real diagonal coordinate basis gives an independent weaker certificate.
                diagonal=np.sum(np.arccos(np.clip(np.diag(w)/s,-1,1))**2)
                assert dist+1e-9>=diagonal
                reachable_distance=np.sum(np.angle(np.linalg.eigvals(target))**2)
                assert reachable_distance+1e-7>=dist
                dof=(n*n+2*n-2)//(2*n-1)
                k=np.arange(dof,max(4096,dof*20))
                floors={}
                for label,retention,loss_db in [('fresh',0.,.5),('stored_optimistic',.99*10**(-.8/10),.5),('fresh_reduced_loss',0.,.1)]:
                    A=(1-retention)*1000*dist/(.032*.25*n**3)
                    c=60000*HNU_DATA*(1-10**(-loss_db/10))/(.121*n)
                    terminal=60000*HNU_DATA*(1-1/s**2)/(.121*n)
                    curve=A/k+c*k+terminal
                    ix=np.argmin(curve)
                    floors[label]=dict(visits=int(k[ix]),pump_field_floor=float(A/k[ix]),data_restoration_floor=float(c*k[ix]),
                            terminal_floor=float(terminal),conditional_total_floor=float(curve[ix]),per_vector_pj=float(curve[ix]*n*n/1000))
                rows.append(dict(width=n,seed=seed,headroom=headroom,real_control_count_lower_bound=int(dof),
                        spectral_geodesic_sq=float(dist),basis_diagonal_sq=float(diagonal),
                        specific_dilation_geodesic_sq=float(reachable_distance),bounds=floors))
    out=dict(sequence=17,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='005/007/012',
        name="Design a least-action Hankel pump schedule under a certified native-block angular-motion bound",
        construction="For Re(U)=W/s, launch an orthonormal real matrix O into q and zero a, where O diagonalizes (W+Wᵀ)/(2s). Column j of UO must traverse the complex unit sphere by at least theta_j=acos(lambda_j); the prescribed real dot product with its starting vector is lambda_j. The sum of each generator's Frobenius norm bounds the Euclidean norm across these angular distances by the triangle inequality. For real symmetric Hankel generator H, ||H||²_F=sum m_k h_k²<=N||h||². Cauchy therefore gives sum_l||h_l||² >= sum_j acos(lambda_j)^2/(NL) at L visits. Use one real programmable tap per tooth, so universal exact native matrices also need L(2N−1)>=N² independently. Choose integer L to minimize the optimistic pump plus data restoration floor; compiled paths can be compared to the resulting width/energy envelope.",
        hypothesis="A fresh bounded-width two-band control trajectory has a geometric pump floor plus cumulative optical loss that can be optimized over visit count. This separates impossible design targets from compiler or pump-efficiency deficiencies.",
        falsifier="Check both the coordinate-diagonal lower bound and the eigenphase geodesic of a specific legal complex unitary dilation on four seeded supplied dense matrices per width. The latter must dominate the claimed universal lower bound. Compare prospective trajectories using the same external W and s.",
        assumptions="Bound specific to real W and two-band real-Hankel coherent occupation (not all architectures), fixed native 60k unit photons, uniform 0.5 dB per-visit loss restored immediately at 12.1%, no extra arbitrary passive in-band unitary per visit, .032/pJ slope and 25% source. For isotropic unit-RMS input, at least the data-color photon energy per quantum is needed anywhere in the loss-replaced circuit, with s≥1 native restoration at output; SFG idler is shorter-wavelength. Stored energy bound gives credit for full assumed retained fraction of every incidence, even program changes and first pulses; it is an optimistic mathematical floor and cannot be used as a schedule. Exact compile assumption, ideal phase-matching and noise-free electronics. No inference of reachability or complete hardware cost.",
        rows=rows)
    (OUT/'proposal-017.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in rows:
        if r['headroom']==1.01 and r['seed']==261126:print(r['width'],r['bounds']['fresh'])
if __name__=='__main__':run()
