"""Weak-field necessary energy and cold-state bounds for fixed passive ring loading and readout."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import math
from scipy.optimize import minimize, minimize_scalar
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def efficiency(V,rs,ri,drive,read):
    t=np.arange(V);s=np.power(rs,t)*(np.sqrt(1-rs**2) if drive=='passive' else 1)
    i=np.power(ri,V-1-t)*(np.sqrt(1-ri**2) if read=='passive' else 1)
    # Unitary temporal Fourier basis: over an isotropic ensemble of dense W
    # the V phase taps carry equal expected energy. Undoing each traversal
    # amplitude incurs inverse-square source cost. Empty/guard losses ignored.
    return s*i

def best(V,drive,read):
    def score(x):
        m=dict(zip([a for a in ('s','i') if (a=='s' and drive=='passive') or (a=='i' and read=='passive')],x))
        eff=efficiency(V,m.get('s',1.),m.get('i',1.),drive,read)
        return np.mean(eff**(-2))
    num=(drive=='passive')+(read=='passive')
    ans=minimize(score,[.96]*num,method='L-BFGS-B',bounds=[(.05,.999999)]*num)
    if not ans.success:raise ValueError(ans.message)
    ix=iter(ans.x);rs=next(ix) if drive=='passive' else 1.;ri=next(ix) if read=='passive' else 1.
    return rs,ri,float(ans.fun)
def run():
    ref=json.loads((ROOT/'parametric/pilot-dense-stationary-edge.jsonl').open().readline())['result']
    l=ref['layers'][0];n=ref['n'];V0=ref['physical_base_geometry']['visits_per_guide'];rows=[]
    nativeT=40.;site=ref['physical_base_geometry'];nsite=site['physical_guides'];G=site['sum_gate_on_ps_per_vector']
    for V,(dw,rw) in product((2,4,8,16,34,64),[('passive','passive'),('active','passive'),('passive','active')]):
        rs,ri,mult=best(V,dw,rw)
        # Time to reduce a residual *amplitude* after a word. Errors can be
        # coherent and data dependent. Report each path independently.
        dark={}
        for name,r,mode in [('signal',rs,dw),('idler',ri,rw)]:
            if mode=='passive':dark[name]=math.ceil(math.log(.01)/math.log(r))
        item=dict(visits=V,injection=dw,extraction=rw,signal_self_field=rs,idler_self_field=ri,
            mean_weight_pump_launch_multiplier=mult,extra_required_weight_db=10*np.log10(mult),circulations_to_one_percent_leak_amplitude=dark)
        if V==V0:
            wg=l['weight_pump_pj'];og=l['restoration_pj'];gj=l['gate_pj']
            # Best-case boundary removes all local gates, even in the design
            # that actually retains one active coupler. Leave just native ports.
            parent=(2*site['h']*nativeT+2*ref['config']['restorer_read_margin_ps']*site['h'])/50
            lower=(wg*mult+og+parent)*1000/n**2
            logg=ref['config']['gain_db']*math.log(10)/20
            def repartition(b):
                return wg*mult*np.exp(2*b)+og*((logg-b)/logg)**2+parent
            opt=minimize_scalar(repartition,bounds=(-10.,0.),method='bounded')
            item.update(favorable_repartition_fj_MAC=opt.fun*1000/n**2,extra_ideal_output_gain_db=-20*opt.x/math.log(10),
                   repartition_assumptions='Phase-sensitive ideal exponential field gain, constant recycling fraction, no excess noise, compression, filtering or carryover penalty.')
            item.update(matched_parent_n=n,active_parent_fj_MAC=l['with_1V_gates_fj'],conditional_fj_MAC_at_fixed_gain_efficiency=lower,
                   gated_parent_button_pJ=gj,remaining_shared_ports_pJ=parent,skipping_carryover_and_clear=True)
        rows.append(item)
    (HERE/'fixed-couplers.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':run()
