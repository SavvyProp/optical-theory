"""On-hardware, 64-probe calibration occupancy and incremental optical electricity.

The original weak masks receive 64 measured probes. A conservative full cold
reload starts the corrected 96-vector deployment. Probe acquisition, online
matrix solving, weight preparation and any monitor receiver are unpriced.
"""
import json
import numpy as np
from scipy.linalg import hadamard
from tile_packet import HERE,make_w
from tapered_fit import TaperedFit
from taper_holdout import BASE
from local_area import local


def measure(c,seed):
    rng=np.random.default_rng(seed);n=c['m']*c['k'];w=make_w(rng,n,'dense');o=TaperedFit(c,w,701)
    calrng=np.random.default_rng(701+3451327);x=hadamard(n)*calrng.choice([-1,1],size=n);x=x[:,calrng.permutation(n)]
    _,mean,_=o.flow(o.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(12,n))),None,None,rng,training=True)
    ret=None;st=np.full((1,c['m']),min(o.c['cap_gain'],o.c['gain']+o.c['trim'])*np.log(10)/10);power=[]
    for z in x:
        raw,ret,stats=o.flow(o.encode(z[None]),ret,mean,rng)
        _,_,st,soa,ase,_=o.amplifier(raw,st,rng);power.append((stats['pump_pJ'],soa,ase))
    return np.sum(power,axis=0)


def main():
    h=[json.loads(x) for x in (HERE/'taper-fixed-holdouts.jsonl').open()];out=[]
    for row in h:
        if not row['case'].startswith('dense B') or row['seed'] not in [12053717,50198734]:continue
        sr=row['result'];c=sr['settings'];inf=sr['stage'][0]['core_fJ_per_MAC'];m=c['m'];n=m*c['k'];R=c['reads']
        cost=measure(c,row['seed']);g=local({**c,'family':'taper','pack':2,'gate_mm':1.9,'wrapper':c['wrapper']})
        optical=(inf*R+cost.sum()*1000/n**2)/R
        out.append(dict(case=row['case'],seed=row['seed'],cal_vectors=n,inference_vectors=R,cal_wall_pump_pJ=float(cost[0]),cal_wall_SOA_pJ=float(cost[1]),cal_wall_ASE_pJ=float(cost[2]),
            mean_cal_fJ_per_MAC=float(cost.sum()*1000/(n*n*n)),inference_only_core_fJ_MAC=inf,pay_per_weight_hardware_cal_core_fJ_MAC=float(optical),
            raw_issue_ps=g['issue_ps'],raw_Gvector_s=g['Gvector_s'],raw_TOPS=g['useful_TOPS'],effective_Gvector_s=g['Gvector_s']*R/(R+n),effective_TOPS=g['useful_TOPS']*R/(R+n),
            area_mm2=g['estimated_area_mm2'],per_matrix_cal_per_use_wall_pJ=float(cost.sum()/R),
            receiver_readouts_complex_waveforms=n*m,full_table_samples_per_readout=c['samples'],
            fraction_steady_after_paid_cal=R/(R+n),unpriced='measurement receivers, ADC, classical solve, probes for reservoir-model calibration, pump preparation/rewrite, always-on bias'))
    (HERE/'calibration-occupancy.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
