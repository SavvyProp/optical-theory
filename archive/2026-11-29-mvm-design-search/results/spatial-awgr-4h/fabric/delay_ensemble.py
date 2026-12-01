"""Independent static-program qualification under site delay spread and thermal drift.

Weak exact native channel case. No time apertures, ASE, dynamic jitter, or
nonlinear backaction here. Report full rank, calibrated pump power inflation,
and error after a held-out thermal perturbation to both register populations.
"""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from banked_star import NativeBanks
from bank_holdouts import setup
from walk_program import Block
HERE=Path(__file__).resolve().parent

def measure(name,pitch_scale,hop,asbuilt,thermal,seed):
    c,gg=setup(name,'nominal');c.update(cache_basis=False,defer_program=True,fit_steps=0,walk_ps=0.,idler_walk_ps=0.,
        signal_hop=1+hop,idler_hop=hop,as_built_signal_fs=asbuilt,as_built_idler_fs=asbuilt,
        temperature_signal_fs=thermal,temperature_idler_fs=thermal,walk_scale_error=pitch_scale,xt_db=20.)
    op=NativeBanks(c,None,seed);h,F,S=op.h,op.f,op.sites
    addr=op.pump_u;r=addr[:,None]-op.grid;valid=(r>=0)&(r<F);rng=np.random.default_rng(884771)
    cal_s=op.known_s.copy();cal_i=op.known_i.copy();conds=[];p0=pp=er=dn=0.
    for bi in range(h):
        for bo in range(h):
            w=rng.normal(size=(F,F))/np.sqrt(op.n);target=np.where(valid,w[r.clip(0,F-1),op.grid],0.)
            op.known_s=np.zeros(S);op.known_i=np.zeros(S);ref=Block(op,bi,bo)
            p0+=np.linalg.norm(np.linalg.solve(ref.linear,target.T))**2
            op.known_s=cal_s;op.known_i=cal_i;cal=Block(op,bi,bo)
            u,s,vh=np.linalg.svd(cal.linear,full_matrices=False);conds.append(float(s[0]/max(1e-18,s[-1])))
            # The real holdout compiler rejects kappa above 100,000. Finite
            # regularization here permits percentile reporting of failed draws.
            z=(vh.conj().T@(u.conj().T@target.T/np.maximum(s[:,None],s[0]*1e-12))).T
            pp+=np.linalg.norm(z)**2
            op.known_s=op.actual_s;op.known_i=op.actual_i;act=Block(op,bi,bo)
            corrected=z*np.exp(-2j*np.pi*(addr[:,None]-(F-1))*(act.idler_error-cal.idler_error))
            delivered=corrected@act.linear.T;er+=np.linalg.norm(delivered-target)**2;dn+=np.linalg.norm(target)**2
    return dict(architecture=name,radix=c['partial'],n=op.n,fs=asbuilt,thermal_fs=thermal,clock_scale_error=pitch_scale,
        signal_hop=hop+1,idler_hop=hop,seed=seed,max_condition=max(conds),pump_power_inflation_db=float(10*np.log10(pp/p0)),
        weak_all_basis_and_exterior_rms=float(np.sqrt(er/dn)),compiler_would_reject=max(conds)>1e5)

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='static-delays');ap.add_argument('--cases',nargs='+',default=['two-64','one-128','two-128']);ap.add_argument('--seeds',type=int,default=20);a=ap.parse_args()
    path=HERE/(a.name+'.jsonl.gz');gt=set()
    if path.exists():
        with gzip.open(path,'rt') as f:
            for row in map(json.loads,f):gt.add((row['architecture'],row['idler_hop'],row['fs'],row['thermal_fs'],row['clock_scale_error'],row['seed']))
    for seed in range(430081,430081+a.seeds):
        for name in a.cases:
            for hop in (0,-1,1):
                for fs,th,scale in [(0.,1.,0.),(2.,1.,0.),(8.,1.,0.),(20.,1.,0.),(40.,1.,0.),(15.,3.,0.),(8.,1.,.01),(8.,1.,.03)]:
                    if (name,hop,fs,th,scale,seed) in gt:continue
                    q=measure(name,scale,hop,fs,th,seed)
                    with gzip.open(path,'at',compresslevel=2) as f:f.write(json.dumps(q,separators=(',',':'))+'\n')
        print(seed,flush=True)
if __name__=='__main__':run()
