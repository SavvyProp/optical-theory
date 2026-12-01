"""Eight independent native quadrature MVMs in series. No interlayer readout or renormalization."""
import datetime,json
import numpy as np
from tile_packet import HERE,make_w
from iq_pair import iq,reals
from independent_holdouts import specs
from final_cohort import rows


def chain(label,c,geo,cls,seed,device,kind,calls=32,depth=8):
    rng=np.random.default_rng(seed);n=2*c['k']*c['m'];ops=[];Ws=[];stats=[[] for _ in range(depth)];num=np.zeros(depth);den=np.zeros(depth);gains=[[] for _ in range(depth)];proj=[[] for _ in range(depth)]
    for i in range(depth):
        W=make_w(rng,n,kind);Ws.append(W);ops.append(cls({**c,'device_seed':device+i},W,device+i))
    for t in range(calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(1,n));y=ops[0].encode(iq(x));truth=x
        for i,o in enumerate(ops):
            W=Ws[i];local=o.encode(iq(reals(o.decode(y))@W.T));truth=truth@W.T;target=o.encode(iq(truth));y,clean,z=o.run(y,rng,t);num[i]+=np.linalg.norm(y-target)**2;den[i]+=np.linalg.norm(target)**2
            gains[i].append(20*np.log10(max(1e-30,abs(np.vdot(local,clean)/np.vdot(local,local)))));proj[i].append(20*np.log10(max(1e-30,abs(np.vdot(target,y)/np.vdot(target,target)))));stats[i].append(z)
    stage=[]
    for i in range(depth):
        e=np.array(stats[i]);R=c['reads'];P=min(R,c.get('reservoir_interleave',1));fp=c.get('image_copies',1);life=c['image_lifetime']
        fixed=(fp*e[:fp,2].mean()+(life-fp)*e[fp:,2].mean())/life;mask=(P*e[:P,1].mean()+(R-P)*e[P:,1].mean())/R # finite holdout hot mean
        stage.append(dict(depth=i+1,full_field_rms=float(np.sqrt(num[i]/den[i])),worst_sample_local_gain_db=float(min(gains[i])),mean_cumulative_gain_db=float(np.mean(proj[i])),
            recurring_core_fJ_MAC=float((mask+fixed+e[:,3:5].sum(axis=1).mean())*1000/n**2),mean_SOApJ=float(e[:,3].mean())))
    return dict(case=label,kind=kind,seed=seed,device_layer_seeds=[device+i for i in range(depth)],calls=calls,N_real=n,stage=stage,layout=geo,
        assumptions='Independent normalized W and raw emitted fields; read count 32 with actual warm fields and reported cold fills weighted to each nominal lifetime.')

def main():
    p=HERE/'eight-stage-iq.jsonl';done=set()
    if p.exists():done={(x['case'],x['kind']) for x in map(json.loads,p.open())}
    _,cc,cl,gg,_=next(v for v in specs() if v[0]=='time128-resident');pc=[('time128-no-probe',cc,gg,cl)]
    pc +=[v for v in rows() if v[0] in ['restored-fold128-offline','same-mode-fold128']]
    with p.open('a',buffering=1) as out:
        for kind in ['orthogonal','dense']:
            for n,c,g,k in pc:
                if (n,kind) in done:continue
                try:
                    with np.errstate(over='raise',invalid='raise'):r=chain(n,c,g,k,69811771,458987,kind)
                    json.dumps(r,allow_nan=False)
                except (ArithmeticError,ValueError) as e:r=dict(case=n,kind=kind,failed=str(e))
                r['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
