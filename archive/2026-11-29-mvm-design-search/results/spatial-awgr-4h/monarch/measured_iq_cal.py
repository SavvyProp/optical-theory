"""Two full optical layers after actually noisy Nreal-probe calibration of each fresh W.

Coherent field readout is assumed ideal apart from modeled optical noise. Each of
the N_real basis vectors goes through the initial mask on the physical clock,
including turn-on, pump returns, SOA energy and reservoir state. The measured
residual, including ASE and waveform error, updates the restricted pump mask.
One corrected weight fill precedes the independent useful vectors. No calibration
weight/electronic measurement energy is silently counted as useful arithmetic.
"""
import datetime,json,math
import numpy as np
from scipy.linalg import hadamard
from tile_packet import HERE,HPJ,make_w
from iq_pair import iq,reals
from iq_energy import ledger
from independent_holdouts import specs


def run(lab,base,cls,geo,seed,dev,R):
    c={**base,'joint_epochs':0,'loaded_epochs':0,'record_source_ledger':True,'reads':R};m=c['m'];n=2*m*c['k'];rng=np.random.default_rng(seed);W=[make_w(rng,n,'dense') for a in range(2)]
    objs=[];cal=[]
    for a,w in enumerate(W):
        o=cls({**c,'deployment_trim_db':0.,'reads':n},w,dev+a);o.c['reads']=n
        X=hadamard(n)*rng.choice([-1,1],size=n) if not n&(n-1) else np.linalg.qr(rng.normal(size=(n,n)))[0]*np.sqrt(n)
        X=X[:,rng.permutation(n)];target=o.encode(iq(X@w.T));actual=np.empty_like(target);ener=[]
        for ti,vec in enumerate(X):
            actual[ti],_,st=o.run(o.encode(iq(vec[None])),rng,ti);ener.append(st)
        error=target-actual;err=float(np.linalg.norm(error)/np.linalg.norm(target));o.fit_real(w,c.get('loaded_step',.65)*np.einsum('ba,bqt->aqt',X,error)/n)
        o.c['trim']+=c.get('deployment_trim_db',0.);o.c['reads']=R
        if hasattr(o,'reservoirs'):o.reservoirs=[None]*min(R,c.get('reservoir_interleave',1))
        else:o.ret=None
        o.mean=o.flow(o.encode(np.zeros((1,n//2))),None,None,rng,True)[1]
        M=np.array(o.pumps);sp=np.fft.fft(M,axis=-1)/o.fs;on=abs(sp)>max(1e-12,abs(sp).max()*1e-9);drive=M-o.refamp*np.array(o.mean)
        keep=np.fft.ifft(np.fft.fft(drive,axis=-1)*on,axis=-1);o.mean=list((M-keep)/o.refamp)
        e=np.array(ener);cal.append(dict(frames=n,pump_pJ=float(e[:,0:2].sum()),SOA_ASE_pJ=float(e[:,3:5].sum()),
             optical_probe_native_laser_pJ=float(n*n*c['brightness']*HPJ/.25),initial_full_rms=err,total_complex_optical_readouts=m*n*o.fs))
        objs.append(o)
    cost=[[],[]];er=np.zeros(2);den=np.zeros(2);gain=[[],[]]
    for t in range(R):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(1,n));truth=x;y=objs[0].encode(iq(x))
        for a,o in enumerate(objs):
            local=o.encode(iq(reals(o.decode(y))@W[a].T));truth=truth@W[a].T;target=o.encode(iq(truth));y,clean,stat=o.run(y,rng,t);cost[a].append(stat)
            er[a]+=np.sum(abs(y-target)**2);den[a]+=np.sum(abs(target)**2);gain[a].append(20*np.log10(max(1e-30,abs(np.vdot(local,clean)/np.vdot(local,local)))))
    ans=[]
    for a,e0 in enumerate(cost):
        st=np.array(e0);calib=cal[a];infer=float(st[:,0:2].sum()+st[:,3:5].sum());C=calib['pump_pJ']+calib['SOA_ASE_pJ'];N=n*n*R
        ans.append(dict(inference_only_fJ_MAC=1000*infer/N,paying_actual_probes_and_corrected_weight_fill_fJ_MAC=1000*(infer+C)/N,
          also_paying_independent_probe_laser_fJ_MAC=1000*(infer+C+calib['optical_probe_native_laser_pJ'])/N,
          full_field_rms=float(np.sqrt(er[a]/den[a])),min_local_gain_db=float(min(gain[a])),calibration=calib,
          physical_W_reloads=2,post_update_mask=ledger(objs[a])))
    return dict(case=lab,seed=seed,device=dev,N=n,useful_vectors=R,actual_physical_frames_per_layer=R+n,oriented_useful_TOPS=geo['useful_real_TOPS']*R/(R+n),layout=geo,stages=ans,
       readout='ideal coherent detector/LO and sampled field; their remaining energy, control and classical solve are additional')

def main():
    p=HERE/'actual-iq-calibration.jsonl';done=set()
    if p.exists():done={(v['case'],v['useful_vectors']) for v in map(json.loads,p.open()) if 'useful_vectors' in v}
    pts={r[0]:r for r in specs()}
    with p.open('a',buffering=1) as out:
        for R in [96,1]:
            for lab in ['time128-resident','wide-fold128-offline']:
                if (lab,R) in done:continue
                _,c,cl,g,_=pts[lab]
                try:
                    with np.errstate(over='raise',invalid='raise'):r=run(lab,c,cl,g,41460773,319847,R)
                    json.dumps(r,allow_nan=False)
                except (ValueError,ArithmeticError) as e:r=dict(case=lab,failed=str(e),useful_vectors=R)
                r['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
