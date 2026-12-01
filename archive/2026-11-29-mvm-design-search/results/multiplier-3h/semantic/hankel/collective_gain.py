"""Restore the commuting collective quadratures of the packed compensated multiplier."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from rectangular_companion import stage
from subvisits import HNU_DATA

def noise_upper(s,k,nphot,twin):
    T=10**(-.5/10)
    if not twin:return (s*s*(k*(1/T-1)+1)-1)/nphot
    # Useful commuting quadrature accumulates loss vacuum but no independent
    # amplifier idler vacuum. Orthogonal error quadrature contracts by T.
    # Upper bound one full vacuum in that orthogonal output quadrature.
    return (s*s*(k*(1/T-1)+1)/4+(s*s-1))/nphot

def main():
    rows=[]
    for n in (16,32,48,64,96,128):
        mats=dense(n,261126);rng=np.random.default_rng(872+n)
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n));y=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n))
        tar=np.concatenate((x,y))@mats[0].T@mats[1].T
        for k in (8,16,24):
            for twin in (False,True):
                for err in (.003,.01):
                    xx=x;yy=y;led=[]
                    for w in mats:
                        xx,yy,r=stage(w,xx,yy,k,.03,err,9,25.,restoration='twin' if twin else 'ordinary')
                        s=max(1.,np.linalg.norm(w,2))
                        r['noise_var']=noise_upper(s,n*k,60000,twin)
                        led.append(r)
                    de=relative(np.concatenate((xx,yy)),tar)
                    v=led[1]['noise_var']+np.sum(mats[1]**2)/n*led[0]['noise_var']
                    no=np.sqrt(v/np.mean(abs(tar)**2))
                    rows.append(dict(width=n,reflector_subvisits=k,restorer='two_mode_PSA' if twin else 'PIA',coupling_mismatch=err,
                         source_teeth=2*n,loaded_pair=de,complex_noise=no,rss_pair=np.hypot(de,no),
                         conditional_core_fj_mac=np.mean([r['core_pump']+r['inline']+r['terminal'] for r in led]),stages=led))
        print(n,flush=True)
    result=dict(sequence=34,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='020/027/032',
       name="Use a conjugate-pair phase-sensitive restorer to damp the pump-imprinting error mode at every traversal",
       construction="After passive loss T in each q/b partner, use a nondegenerate two-mode phase-sensitive amplifier q'=cosh(r)q+sinh(r)b*, b'=cosh(r)b+sinh(r)q*, with r=−ln(T)/2 and corresponding opposite sign on a/e. Across loss+gain, the desired code mean (q+b*)/2 is unchanged; the mismatch (q−b*)/2 is multiplied by T. Both independent signed-real columns survive in commuting collective quadratures. A single central FWM pump can address every matched q_j+b_j frequency sum if the computational sum-frequency pump is centered at twice the native carrier; this changes the archival nonlinear operating point. The near-degenerate Bragg alternative already meets the sum relation.",
       hypothesis="A two-mode phase-sensitive loop amplifier acts as a physical feedback mechanism for the transpose-compensated code and can reduce both added noise and pump distortion. It can amplify the useful real quadrature of each of TWO native columns without attempting to noiselessly amplify both quadratures of a lone mode.",
       falsifier="Compare ordinary restoration and the actual linear two-mode operator after every finite-pump QR waveguide evolution, with 3% parasitic rows, 9-bit programmed weights and imperfect relative couplings. An ideal loss-vacuum plus quantum-limited squeezing covariance bound separately charges the useful quadrature drift, bounded orthogonal noise and ordinary terminal gain.",
       assumptions="This row tests the required Bogoliubov process and its mean/noise implications, not a demonstrated or costed active restorer. Under ideal unit-gain commuting-coordinate restoration each visit adds (1/T−1)/(4Nphot) to the useful real quadrature variance; orthogonal error contracts and has at most one vacuum unit. This yields an optimistic system error until nonlinear pump-noise feedback and actual amplifier noise are verified. The shown gain energy equals modeled added signal/auxiliary energy priced at 12.1%, but the minimum external squeeze-pump bias, threshold, mode matching, phase control, simultaneous response, saturation and boundary optics remain unpriced and are tested in a separate finite-gain model. Ordinary-twin comparison holds waveguide and QPM assumptions fixed. New matrices all cold apart from within-mask pump return.",rows=rows)
    (OUT/'proposal-034.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
