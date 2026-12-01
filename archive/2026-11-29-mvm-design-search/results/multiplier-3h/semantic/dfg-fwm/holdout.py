"""Chronologically locked holdout for loaded Bragg search and QND design choices."""
from pathlib import Path
from math import pi
import json
import numpy as np
from bs_modes import record,ROOT,relative,BRIGHTNESS
from bounded_stress import map_vectors
from temporal_depletion import prep,one_layer
from distribute import qp,EU,stationary,RET
from bs_blocks import matrices
from qnd_full import compile,stage
from qnd_forest import stage as fstage
from residue_time import data


def target(n,seed,kind,gauge):
    rg=np.random.default_rng(seed);chirp=pi*np.arange(n)**2/n if gauge=='formal' else np.zeros(n)
    if kind=='dense':
        w,v=matrices(n,n,seed);probe=np.ones(n)
    else:
        if kind=='constant':probe=np.ones(n);mid=probe;end=probe
        elif kind=='dark':probe=np.ones(n)/np.sqrt(2);mid=np.arange(n)%2.;end=1.-mid
        elif kind=='real_sign':probe=np.sign(np.cos(chirp+.11+.01*seed));mid=probe;end=-mid
        else:probe=np.exp(1j*(chirp+.38));mid=probe;end=np.exp(.6j)*mid
        w=map_vectors(probe,mid,rg,kind=='complex');v=map_vectors(mid,end,rg,kind=='complex')
    x=np.vstack([rg.normal(size=(4,n))+1j*rg.normal(size=(4,n)),probe]);s=np.maximum.reduce([np.ones(len(x)),*(np.max(abs(t),axis=1) for t in (x,x@w.T,x@w.T@v.T))]);return w,v,x/s[:,None]


def brow(c,seed,kind):
    n,b=c['n'],c['b'];cap=n*b+c['cap_add'];w,v,x=target(n,seed,kind,c['code']);a=prep(w,b,cap,c['k'],c['code'],22);d=prep(v,b,cap,c['k'],c['code'],22);pr=c['pre_scale']*max(1.,a['greq']/100,d['greq']/100)
    y,_,r=one_layer(a,x,pr,c['epi'],c['life'],c['spent'],reference_scale=c['refscale']);z,_,s=one_layer(d,y,pr,c['epi'],c['life'],c['spent'],reference_scale=c['refscale']);truth=x@w.T@v.T
    Q=d['H']@qp(a,pr,1.58)@d['H'].conj().T+qp(d,pr,1.58);vv=np.trace(Q).real/BRIGHTNESS
    err=np.sqrt((np.sum(abs(z-truth)**2,axis=1)+vv)/np.sum(abs(truth)**2,axis=1));co=0.;mw=0.
    for t,inp,out,op in ((a,x,y,r),(d,y,z,s)):
        ws,ref=stationary(t['parts'],c['epi'],c['life']);ws/=c['refscale'];ref*=c['refscale'];wm=min(1.,op['mean_regular_matched_weight_energy_ratio']);rr=min(1.,op['mean_regular_matched_ref_energy_ratio']);h=min(8,len(ws)*c['life']);
        wE=sum(ws)*(1+(c['life']-1)*(1-RET*wm))/c['life'];rE=ref*(h+(len(ws)*c['life']-h)*(1-RET*rr))/c['life'];mw=max(mw,(max(ws)+ref)/.04)
        co+=(wE+rE)/.25+EU*((pr-1)*np.mean(np.sum(abs(inp)**2,axis=1))+(1-pr/t['greq'])*np.mean(np.sum(abs(out)**2,axis=1)))/.121
    return dict(seed=seed,case=kind,total_max=float(max(err)),ordinary=relative(z[:-1],truth[:-1]),stress=relative(z[-1],truth[-1]),combined_partial_fj_mac=co*1000/(2*n*n),max_guide_mw=mw)


def record_bragg():
    # Freeze selection to a recorded ordinal, not whichever candidates happen
    # to exist while the holdout computation is running.
    lines=[json.loads(s) for s in (ROOT/'loaded-trials.jsonl').open()];cutoff=3500;pool=[x for x in lines if x['ordinal']<=cutoff and x['metrics']['eligible']]
    selected={}
    for z in sorted(pool,key=lambda x:x['metrics']['scheduled_partial_fj_mac']):
        c=z['config'];tag=(c['n'],c['life'],c['case']);selected.setdefault(tag,z)
    ordered=sorted(selected.values(),key=lambda x:x['metrics']['scheduled_partial_fj_mac'])
    rows=[]
    for z in ordered[:14]:
        c=z['config'];ts=[brow(c,seed,k) for k in ('dense','constant','real_sign','dark','complex') for seed in (1489,3027,5881,9329,11753,15259)]
        er=np.array([t['total_max'] for t in ts]);cost=np.array([t['combined_partial_fj_mac'] for t in ts]);rows.append(dict(training_ordinal=z['ordinal'],config=c,
          train_measured_total=z['metrics']['worst_total_relative'],train_partial=z['metrics']['scheduled_partial_fj_mac'],holdout_trials=len(ts),
          holdout_error_quantiles=[float(q) for q in np.quantile(er,[.5,.9,1.])],holdout_partial_cost_quantiles=[float(q) for q in np.quantile(cost,[.5,.9,1.])],
          holdout_pass_under_10pct=int(np.sum(er<=.1)),holdout_pass_under_10pct_and_10fj=int(np.sum((er<=.1)&(cost<10))),tests=ts))
    record(45,parent=18,name='Frozen architecture selection and independent dense-matrix holdout for the feedback-driven four-field Bragg sweep',
       construction='Freeze candidate training at first 3500 logged trials. Select the lowest-energy eligible setting independently for width, new/17-held W and training stress type, then take the 14 lowest-cost distinct strata when available. Recompile the same device settings on fresh W for six independent roots times five families, and test four unrelated range-bounded complex columns plus a targeted signed/complex column for each W pair. Ordinary dense matrices and independently constructed orthogonal targets preserve constant, signed chirp, dark pattern or complex chirp states.',
       falsifier='Compare the original single-case search admission to all held-out matrices, maximum theoretical full-scale test error including per-instance cascaded 5dB-NF noise, and common partial energy cap. Each sample is evaluated on a separate arbitrary real or complex full W; pass counts are empirical. Do not infer a universal qualification or full system price from the lowest open-loop numerical sample.',
       constraints='The exchange-only passive Bragg rule, finite pump/return, boost/gain and source assumptions persist. Intentional shared training for geometry/choice is separated from holdout RNG seeds. Kerr, signed receiverless frequency reindexing, actual recurrent weight loops, true amplifier saturation, support electronics, and optical program acquisition remain outside this holdout.',training_cutoff=cutoff,tested=rows)


def record_qnd():
    rows=[]
    for n,K,kind,g,style in ((16,2,'full',.179,'symmetric_dispersed'),(32,2,'full',.179,'symmetric_dispersed'),(64,4,'full',.179,'symmetric_dispersed'),
              (64,4,'full',.179,'sequential'),(32,4,'forest',.179,'palindrome'),(64,8,'forest',.179,'palindrome')):
        cases=[]
        for seed in (1793,3079,4583,6539,8311,10211,14083,16301):
            for case in ('dense','constant','dark','real_sign'):
                w,v,x=target(n,seed,case,'formal');x=x.real;cost_factor=1000/(2*n*n);loss=.2+.3/np.sqrt(K)
                if kind=='full':
                    y,r=stage(compile(w),x,g,16.,K,17,style,True,loss);z,s=stage(compile(v),y,g,16.,K,17,style,True,loss)
                    cost=(r['scheduled_all_pj']+s['scheduled_all_pj'])*cost_factor
                else:
                    args=(K,g,16.,'far',True,'walsh','scalar',17,loss,style);y,r=fstage(w,x,*args);z,s=fstage(v,y,*args);cost=(r['total_cost_pj']+s['total_cost_pj'])*cost_factor
                truth=x@w.T@v.T;er=np.linalg.norm(z-truth,axis=1)/np.linalg.norm(truth,axis=1);cases.append(dict(seed=seed,case=case,worst=float(max(er)),stress=float(er[-1]),cost=float(cost),ordinary=relative(z[:-1],truth[:-1])))
        er=np.array([r['worst'] for r in cases]);cost=np.array([r['cost'] for r in cases]);rows.append(dict(n=n,K=K,kind=kind,g=g,style=style,holdouts=len(cases),
          worst_metrics_quantiles=[float(q) for q in np.quantile(er,[.5,.9,1.])],matched_pump_cost_quantiles=[float(q) for q in np.quantile(cost,[.5,.9,1.])],
          selected_precision_and_partial_cost=int(np.sum((er<=.1)&(cost<10))),tests=cases))
    record(46,parent=[38,40,43],name='Disjoint full-matrix holdout of promising phase-cycle orders and mirror-QND Fourier/paired-forest programs',
      construction='For six previously chosen native geometries/orders, compile eight new seeds each for four arbitrary dense matrix families. Each solves a new independent W1 and W2 with five bounded real data columns; benign dense and condition-one signed, constant, dark and sign-preserving profiles are included. Propagate the complete complex output, retaining unwanted quadrature. Compare the observed maximum test-column error and partial scheduled cost with fixed assumptions rather than selecting the best held-out seed.',
      falsifier='Test whether the low errors of one orthogonal all-ones example generalize to unrelated full-rank preserving matrices, including ordinary matrix pairs and different signed interference. Contrast the same N64/K4 architecture with sequential vs symmetric dispersed code and the exact paired-forest subfamily. Sub-10 counts use partial source/boost estimates; the real controls, autonomous storage and native boundaries were challenged in 040–044.',
      constraints='No holdout feedback updates the six selected device settings. This numerical family still omits bright pump quantum noise and physical preparations. The ASE data from 039, clock schedules in 041, true optical weight source in 042/044 and their physical conditionality should be applied before inferring a viable design.',tested=rows)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='bragg':record_bragg()
    else:record_qnd()
