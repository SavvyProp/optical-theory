"""Adapt a one-bit-change Walsh schedule to each arbitrary matrix's intermediate accumulator energy."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from hankel_qnd import programs
from recompiled_qnd import order
from coherent_return import physical_program
from resident_qnd import stage
from complex_qnd_calibration import cov
from folded_qnd import grid

def candidates(w,tries,rng):
    n=len(w);_,h,D=programs(w.real,0);_,hc,_=programs(w.imag,0);H=2*(h+1j*hc);ind=np.add.outer(np.arange(n),np.arange(n));A=(H[:,ind]*D[:,None,:]).reshape(len(D),-1)
    gram=(A@A.conj().T).real;m=len(D);p=(m-1).bit_length();base=order(n,'gray',0);maskw=(m-np.maximum.outer(np.arange(m),np.arange(m)))/m
    def score(s):return np.einsum('ij,ij->',gram[np.ix_(s,s)],maskw)/n
    out=[(float(score(base)),base)];seen={tuple(base)};bits=(base[:,None]>>np.arange(p))&1
    while len(out)<tries:
        perm=rng.permutation(p);walk=bits@(1<<perm);walk^=rng.integers(m)
        if rng.random()<.5:walk=walk[::-1]
        if tuple(walk) in seen:continue
        seen.add(tuple(walk));out.append((float(score(walk)),walk.copy()))
    out.sort(key=lambda v:v[0]);return (out[0],(float(score(base)),base),out[-1]),np.quantile([s for s,_ in out],[0,.1,.5,.9,1]).tolist()

def main():
    rows=[];R=.99*10**(-.8/10)
    for n,pitch in ((32,25.),(64,25.),(96,17.),(128,12.5)):
        rng=np.random.default_rng(98175+n);ws=dense(n,261126);x=rng.uniform(-np.sqrt(3),np.sqrt(3),(8,n));tar=x@ws[0].T@ws[1].T;f=.08;r=.35;K=len(x)
        pg=[physical_program(w,pitch,f,r,317+n+j) for j,w in enumerate(ws)]
        waves=[candidates(p,768,rng) for p in pg];m=len(waves[0][0][0][1]);opt=r*np.sqrt((1+(m*K-1)*(1-R))/((1+(m-1)*(1-R))*(1+(K-1)*(1-R))))
        for k,label in enumerate(('minimum','canonical','maximum')):
            pa=waves[0][0][k][1];pb=waves[1][0][k][1]
            y,A=stage(pg[0],x,pitch,f,opt,'power',2,.05,0.,38193+n,.32,'matched','matched',False,pa)
            z,B=stage(pg[1],y,pitch,f,opt,'power',2,.05,0.,68451+n,.32,'matched','matched',False,pb)
            a,u=cov(pg[0],n//8,f,.61);b,v=cov(pg[1],n//8,f,.61);P=b@a[:n];V=P@P.T/(4*60000)+b@u[:n,:n]@b.T+v
            sig=np.sqrt(np.trace(V)/(n*np.mean(tar*tar)));er=relative(z,tar)
            rows.append(dict(width=n,grid=grid(n,pitch),selection=label,actual_columns=K,distinct_gray_orders_per_matrix=768,
              single_bit_gray=True,mean_ideal_intermediate_norm_fraction=[waves[i][0][k][0] for i in (0,1)],surrogate_quantiles=[w[1] for w in waves],physical_orders=[pa.tolist(),pb.tolist()],
              actual_two_stage_error=er,canonical_noise_proxy=sig,combined=np.hypot(er,sig),group_energy_fj_mac=(A['total_fj_mac']+B['total_fj_mac'])/2,stages=[A,B]))
        print(n,flush=True);save(rows,False)
    save(rows,True)
def save(rows,done):
    d=dict(sequence=73,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='055/065/066/071',
       name='Choose a per-W one-bit Gray order to minimize accumulated optical power while preserving every nominal Hankel product',
       construction='The ideal folded-QND accumulator transfer is independent of the order of its real Walsh-Hankel partial matrices Kμ. For an isotropic input, its mean accumulator brightness after t masks is ||Σ≤t Kμ||²_F. Form the Gram matrix of all partial operators, enumerate 768 distinct bit-permuted/XOR Gray schedules per supplied W and select the minimum of the sum of those powers. Every transition still flips a single Walsh sign bit. Select before test input generation and hold a whole independent batch of eight columns under each mask. Include the canonical and maximum-energy schedules as physical controls, keeping the same actual complex programs and seeded pump returns.',
       hypothesis='Legal ordering offers a degree of freedom independent of passive component count or number of source teeth. Lower internal accumulator brightness can reduce inline gain cost and loading feedback; it may instead disturb an existing calibration because true Kerr and finite pump dynamics do not commute.',
       falsifier='Two new deterministic compiled matrices, 768 cheap schedules each, and physically propagate three counterfactual choices through both independent, finite managed FWM systems including all six temporal modes and returned pulses over real K=8 columns. Report exact physical schedules, prior score distribution, actual gained optical energy, group field error and the canonical covariance proxy.',
       assumptions='The complex controls were calibrated on the canonical order, so performance off that order honestly includes calibration transfer error. A revised order needs programmable timing of source packets and dynamic selection among the log2 M sign masks, with control/routing energy unpriced. The added noise estimate uses the canonical order covariance and is explicitly a proxy when sequence changes. Same FWM manifold/selectivity, gain, material and batch-queue assumptions as 066/071.',rows=rows)
    z=OUT/'proposal-073.tmp';z.write_text(json.dumps(d,indent=2)+'\n');z.replace(OUT/'proposal-073.json')
if __name__=='__main__':main()
