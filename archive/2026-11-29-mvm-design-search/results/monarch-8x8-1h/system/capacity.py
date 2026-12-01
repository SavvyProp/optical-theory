"""Check the star compiler on physical sum/difference addresses at multiple widths."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def audit(g,k,seed):
    n=g*k;rs=np.random.default_rng(seed);w=rs.normal(size=(n,n));w/=np.linalg.norm(w,axis=1,keepdims=True)
    q=np.arange(2*n-1);i=np.arange(k);worst=outer=program=0.;active=0
    for p in range(g):
        cols=p+g*np.arange(k);o=q[:,None]-cols
        h=np.exp(-2j*np.pi*o[:,:,None]*i/n)/np.sqrt(k)
        inside=(o>=0)&(o<n);target=np.zeros(o.shape)
        target[inside]=w[o[inside],np.broadcast_to(cols,o.shape)[inside]]
        masks=np.einsum('qji,qj->qi',h.conj(),target)
        replay=np.einsum('qji,qi->qj',h,masks)
        worst=max(worst,np.max(abs(replay[inside]-target[inside])))
        outer=max(outer,np.max(abs(replay[~inside])))
        program+=np.sum(abs(masks)**2);active=max(active,int(np.max(np.sum(abs(masks)>1e-12,axis=0))))
    pitch={16:25,36:25,64:25,128:25,256:12.5}[n]
    return dict(width=n,signal_groups=g,nonlinear_guides=k,broadband_bypasses=max(0,g-k),guide_transits=g*k,visits_per_vector=g,independent_real_macs_per_guide_transit=n,mask_coefficients_in_program=g*k*(2*n-1),peak_active_pump_teeth_per_guide=active,pump_union_teeth=2*n-1,pitch_ghz=pitch,pump_union_span_thz=(2*n-2)*pitch/1000,
        first_order_basis_max_abs=float(worst),outside_native_max_abs=float(outer),sum_program_optical_energy_relative_to_W=float(program/np.sum(abs(w)**2)),max_differential_shift_ps=1000*(k-1)/(pitch*n))
if __name__=='__main__':
    rows=[audit(g,k,710) for g,k in [(4,4),(6,6),(8,8),(16,8),(16,16)]]
    assert max(r['first_order_basis_max_abs'] for r in rows)<1e-12
    assert max(r['outside_native_max_abs'] for r in rows)<1e-12
    (HERE/'capacity.json').write_text(json.dumps(rows,indent=2)+'\n')
