"""Estimate field-gain spread and replay the actual weakest/strongest held-out input directions.

The fitted real operator uses a separate rotated full-power orthogonal basis. All
subsequent directions are actually propagated. Results for dense poorly-conditioned
targets explicitly project onto singular values >= 10% of the largest, then compare
the remaining weakest direction separately. Hardware is allowed no W probes here.
"""
import datetime,json
import numpy as np
from scipy.linalg import hadamard
from independent_holdouts import specs
from tile_packet import HERE,make_w
from iq_pair import iq,reals

def operator(lab,cc,cls,geo,wide,kind,seed,dev):
    rng=np.random.default_rng(seed);m=cc['m'];n=m*cc['k']*(2 if wide else 1);w=make_w(rng,n,kind);c={**cc,'device_seed':dev,'reads':96,'return_calibration':'nominal','joint_epochs':0,'loaded_epochs':0,'issue_ps':geo['issue_ps']}
    obj=cls(c,w,dev);record=0;ret=None
    if wide:
        def enc(x):return obj.encode(iq(x))
        def dec(z):return reals(obj.decode(z))
    else:
        if c.get('deployment_trim_db'):obj.c['trim']+=c['deployment_trim_db']
        if 'mean' not in vars(obj):
            ref=obj.encode(np.zeros((1,n)));mean=obj.flow(ref,None,None,rng,training=True)[1]
            if hasattr(obj,'finalize_return'):mean=obj.finalize_return(mean)
        else:mean=obj.mean
        state=np.full((1,m),min(obj.c['cap_gain'],obj.c['gain']+obj.c['trim'])*np.log(10)/10)
        def enc(x):return obj.encode(x)
        def dec(z):return obj.decode(z).real
    def run(x):
        nonlocal ret,state,record
        inp=enc(x);target=enc(x@w.T)
        if wide:out,clean,energy=obj.run(inp,rng,record)
        else:
            if record%96==0:ret=None
            y,ret,_=obj.flow(inp,ret,mean,rng);out,clean,state,_,_,_=obj.amplifier(y,state,rng)
        record+=1;g=np.vdot(target,clean)/max(1e-30,np.vdot(target,target).real)
        return dec(clean)[0],float(20*np.log10(max(1e-30,abs(g)))),float(np.linalg.norm(out-target)/max(1e-30,np.linalg.norm(target)))
    for _ in range(8):run(rng.uniform(-np.sqrt(3),np.sqrt(3),(1,n)))
    U,S,Vh=np.linalg.svd(w,full_matrices=False);good=S>=.10*S[0];X=np.linalg.qr(rng.normal(size=(n,n)))[0]*np.sqrt(n)
    Y=np.array([run(xx[None])[0] for xx in X]);M=Y.T@X/n
    rel=M@Vh[good].T/S[good];A,s,V=np.linalg.svd(rel,full_matrices=False)
    dirs={'smallest_requested_singular':Vh[-1],'largest_requested_singular':Vh[0],
          'flat_all_input':np.ones(n)/np.sqrt(n),'beam_aligned_row':np.sign(w[0])/np.sqrt(n),
          'predicted_weakest_gain_at_10pct':(V[-1]/S[good])@Vh[good],'predicted_strongest_gain_at_10pct':(V[0]/S[good])@Vh[good]}
    panel={}
    for nm,xx in dirs.items():
        d=xx/np.linalg.norm(xx)*np.sqrt(n);_,g,e=run(d[None]);panel[nm]=dict(observed_clean_gain_db=g,full_field_rms=e,requested_output_l2=float(np.linalg.norm(w@d)))
    return dict(case=lab,kind=kind,N=n,seed=seed,device=dev,full_power_basis_columns=n,relative_model_singular_gain_db=[float(20*np.log10(s[-1])),float(20*np.log10(s[0]))],
       requested_spectrum_range=[float(S[-1]),float(S[0])],retained_dimension=int(sum(good)),minimum_singular_threshold=.1,heldout_directions=panel,source_uses_matrix_specific_hardware_probes=False)

def main():
    p=HERE/'directional-audit.jsonl';done=set()
    if p.exists():done={(r['case'],r['kind']) for r in map(json.loads,p.open())}
    pts={v[0]:v for v in specs()}
    with p.open('a',buffering=1) as out:
        for kind in ['orthogonal','dense','permutation','rank-half']:
            for lab in ['A64-matched','time128-resident','fold64-offline','wide-fold128-offline']:
                if (lab,kind) in done:continue
                try:
                    with np.errstate(over='raise',invalid='raise'):r=operator(*pts[lab],kind,85917341,217711)
                    json.dumps(r,allow_nan=False)
                except (ValueError,ArithmeticError) as e:r=dict(case=lab,kind=kind,failed=str(e))
                r['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
