"""Replicate a fixed coherent-return operating point on independent matrices and contrasting legal inputs."""
import json,sys
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from coherent_return import physical_program
from resident_qnd import stage
from complex_qnd_calibration import cov
from folded_qnd import grid

def one(width,seed,kind):
    n=width;pitch=25. if n==64 else 17.;f=.08 if n==64 else .1;rf=.35;K=12;R=.99*10**(-.8/10);m=1<<(n-1).bit_length()
    rg=np.random.default_rng(seed+n);ws=list(dense(n,seed))
    if kind=='orthogonal':ws=[np.linalg.qr(w)[0] for w in ws]
    elif kind=='rank_dependent':
        for w in ws:w[-3:]=w[:3]
    elif kind=='wide_spectrum':
        def svmat(w):
            u,s,v=np.linalg.svd(w);sv=np.geomspace(1,.002,n);return (u*sv)@v
        ws=[svmat(w) for w in ws]
    X=rg.uniform(-np.sqrt(3),np.sqrt(3),(K,n));X[8]*=.1;X[9]=0;X[9,0]=np.sqrt(3);X[10]=0;X[11]=np.sqrt(3)*np.sign(ws[0][0])
    idx=np.arange(K);pp=[physical_program(w,pitch,f,rf,seed+j) for j,w in enumerate(ws)]
    opt=rf*np.sqrt((1+(m*K-1)*(1-R))/((1+(m-1)*(1-R))*(1+(K-1)*(1-R))))
    Y,A=stage(pp[0],X,pitch,f,opt,'power',2,.05,0.,4893+n,.32,'matched','matched');Z,B=stage(pp[1],Y,pitch,f,opt,'power',2,.05,0.,11876+n,.32,'matched','matched')
    tar=X@ws[0].T@ws[1].T;T=X@ws[0].T;P,v1=cov(pp[0],n//8,f,.61);Q,v2=cov(pp[1],n//8,f,.61);op=Q@P[:n];V=op@op.T/(4*60000)+Q@v1[:n,:n]@Q.T+v2
    noise_abs=np.sqrt(np.trace(V)/n);rows={}
    for label,ix in [('eight_uniform',slice(0,8)),('low_brightness',8),('one_hot',9),('zero',10),('native_headroom_aligned',11)]:
        t=tar[ix];e=np.sqrt(np.mean(abs(Z[ix]-t)**2));rr=np.sqrt(np.mean(t*t));rows[label]=dict(absolute_loaded=e,reference_rms=rr,
            relative_loaded=e/rr if rr else None,relative_plus_gain=np.hypot(e,noise_abs)/rr if rr else None,
            exact_first_stage_peak=float(np.max(abs(T[ix]))),exact_final_peak=float(np.max(abs(t))),actual_final_peak=float(np.max(abs(Z[ix]))))
    return dict(width=n,matrix_seed=seed,matrix_kind=kind,grid=grid(n,pitch),source_fresh_pumps_and_queue_fj_mac=(A['total_fj_mac']+B['total_fj_mac'])/2,
        fixed_column_group=K,internal_brightness=f,noiseless_input_tasks=rows,absolute_vacuum_proxy=noise_abs,
        new_matrix_singular_extrema=[[float(np.linalg.norm(w,2)),float(np.linalg.svd(w,compute_uv=False)[-1])] for w in ws],stages=[A,B])

def run(shard):
    configs=([(64,144337,'dense'),(64,462217,'orthogonal'),(96,442381,'dense'),(64,995641,'wide_spectrum')] if shard==0 else
            [(64,993177,'dense'),(64,731613,'rank_dependent'),(96,826211,'dense'),(96,644791,'orthogonal')])
    dest=OUT/f'holdout-{shard}.json';rows=[]
    for n,s,k in configs:
        rows.append(one(n,s,k));tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(rows));tmp.replace(dest);print(n,k,flush=True)
def merge():
    rows=[]
    for k in range(2):
        p=OUT/f'holdout-{k}.json'
        if p.exists():rows.extend(json.loads(p.read_text()))
    d=dict(sequence=74,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=len(rows)==8,parent='065/066/071/072',
      name='Hold a single resident-QND operating point fixed on new matrix seeds, rank-deficient and ill-conditioned maps, and legal high-crest input',
      construction='Use one fixed K=12 coherent-injection return setting, 0.05 dB inter-mask storage, two sign interfaces and 0.35 reference ratio, with internal brightness fixed by flexible width. Each genuinely new W receives the same deterministic one-update calibration algorithm, with no search over its held-out inputs or operating point.',
      hypothesis='An arbitrary-matrix compiler can exist while a favorable energy/fidelity operating point depends on the statistical matrix and data class. Separating absolute native field noise from relative RMS is essential for small signals, near-null outputs and worst-case legal input alignment.',
      falsifier='Independently supplied dense, dense orthogonal, rank-deficient and wide-singular-spectrum W pairs at N64/96. Per batch, eight random dense x and four additional bounded inputs (0.1 brightness, one-hot, zero and a first-row sign-aligned input). Full six-field loaded two-stage simulation and actual shaped pump in each preceding column are retained; report true first-stage native overshoot, exact target output RMS, loaded and noise errors, and new-matrix energy for every matrix separately.',
      assumptions='All returned fields and energy are scoped as in 071. Relative accuracy for a near-zero map can be arbitrarily poor or undefined at a zero target; absolute error is always listed. A legal input can generate mathematically out-of-range true Wx; its native overshoot is explicitly reported and receives no usable arbitrary-depth credit. Full reported values retain Gaussian ASE proxy, selective manifolds and hypothetical matched opposite nonlinear media. Multiple new W challenge generality but cannot prove any finite hardware fidelity for every possible W.',rows=rows)
    p=OUT/'proposal-074.tmp';p.write_text(json.dumps(d,indent=2)+'\n');p.replace(OUT/'proposal-074.json')
if __name__=='__main__':
    if sys.argv[1]=='merge':merge()
    else:run(int(sys.argv[1]))
