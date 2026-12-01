import json,itertools,argparse
from type0_loaded import HERE,evaluate,NativePair,np,PHOTON,SOA,norms

def scouts():
    for profile in ('fit-0','fit-0-rev','fit-2','uniform','flat'):
        for pitch in (12.5,25,40,50):
            for hops in (.15,.35,.65):
                for db in (27.5,29.):
                    for br in (110000,180000):
                        yield dict(profile=profile,pitch=pitch,hops=hops,db=db,bright=br,ns=256,port_db=1.4)

def stress():
    for profile in ('fit-0','fit-0-rev','flat'):
        for ph in (0.,.002,.006,.012,.025):
            for kind in ('dense','identity','aligned','null'):
                yield dict(profile=profile,phase_error=ph,kind=kind,hops=.15,port_db=1.4,ns=384)

def evaluate_fast(c,calls=3):
    # Separate program/validation/test vectors. Price R actual cold pulses +
    # stationary mean return drive; loaded histories explicitly propagate for
    # the first several independent columns.
    d=NativePair(**c);rng=np.random.default_rng(c.get('seed',552)+32)
    tr=rng.uniform(-np.sqrt(3),np.sqrt(3),(3,64));_,mu,_=d.flow(tr,train=True)
    st=None;ef=0.;ee=0.;eout=0.;v=0.;outof=0.;fresh=0.;first=0.;reused=0.;deplete=[];gays=[]
    for j in range(calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(2,64))
        y=x@d.w.T
        b,st,e=d.flow(x,mu,st,cold=j==0)
        er=norms(b-y);en=norms(y)
        ee+=er;v+=en;eout+=norms(b);outof+=e['oob_idler_normalized']*len(x)
        if j==0:first=e['pump_source_this_pj'];fresh=e['fresh_pump_source_pj']
        else:reused=e['pump_source_this_pj']
        deplete.append(e['pump_depleted_fraction'])
        pr=np.sum(b*y.conj(),axis=1)/np.sum(abs(y)**2,axis=1)
        gays.extend((20*np.log10(abs(pr))).tolist())
    count=2*calls;ase=64*(d.g-1)/d.br
    amp=eout/count*d.br*PHOTON*(1-1/d.g)/SOA
    pump=(first+(d.reads-1)*reused)/d.reads
    return dict(config=c,min_pair_amplitude=d.min_abs,W_weighted_inverse_power=d.mean_inverse,
        independent_vectors=count,quantum_modal_rms=np.sqrt((ee+count*ase)/v),
        deterministic_modal_rms=np.sqrt(ee/v),pre_terminal_oob_to_ideal=outof/v,
        pump_fj_mac=pump*1000/4096,amp_fj_mac=amp*1000/4096,
        retained_fj_mac=(amp+pump)*1000/4096,fresh_fj_mac=(amp+fresh)*1000/4096,
        min_proj_db=min(gays),median_proj_db=np.median(gays),mean_pump_depletion=float(np.mean(deplete)))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('scout','stress'));opts=ap.parse_args()
    with (HERE/('type0-'+opts.mode+'.jsonl')).open('w') as dst:
        for p in scouts() if opts.mode=='scout' else stress():
            e=evaluate_fast(p) if opts.mode=='scout' else evaluate(p)
            if opts.mode=='scout' and not all(
                np.isfinite(value) for value in e.values() if isinstance(value,(int,float))
            ):
                e={'config':p,'status':'rejected','reason':'Nonfinite propagation under the inferred inverse mask.'}
            dst.write(json.dumps(e,allow_nan=False)+'\n');dst.flush()
