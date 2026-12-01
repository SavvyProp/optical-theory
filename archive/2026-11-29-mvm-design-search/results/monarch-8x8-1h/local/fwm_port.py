"""Physical CRT pulse-port audit of the compensated Bragg-scattering hypothesis."""
import numpy as np
import json
from fwm_dense import Dense,HERE
from type0_port import CRT,config

def evaluate(epi,sections,scale,seed,kind,code='flat',gd=29.,bright=180000,samples=360,steps=24,calls=6):
    r=np.random.default_rng(seed);c=config(25.,{},seed,calls=calls);c.update(gain_db=gd,bright=bright,samples=samples);wp=CRT(c)
    mis=.05 if sections>1 else 0.;loss=.1 if sections>1 else 0.
    u=np.arange(64)
    native_code={'flat':np.ones(64,complex),'quadratic':np.exp(1j*np.pi*(u+1)*u/64),
        'random':np.exp(2j*np.pi*np.random.default_rng(1942).random(64))}[code]
    wp.tone*=native_code[:,None]
    stages=[Dense(epi,mis,loss,sections,r,k,ns=samples,steps=steps,gd=gd,wrapper=wp,scale=scale,bright=bright,
                  native_code=native_code) for k in (kind,'dense')]
    means=[];stores=[None,None];states=[];wallet=[[],[]];ee=np.zeros(2);yy=np.zeros(2);gains=[[],[]]
    for m in stages:
        tr=wp.encode(r.uniform(-np.sqrt(3),np.sqrt(3),(3,64)))
        _,mu,_=m.flow(tr,training=True);means.append(mu)
        states.append(np.full(2,np.log(m.G)+c['trim_db']*np.log(10)/10))
    residence=[]
    for j in range(calls):
        x=r.uniform(-np.sqrt(3),np.sqrt(3),(2,64));v=wp.encode(x)
        for i,m in enumerate(stages):
            o,stores[i],p=m.flow(v,stores[i],means[i]);x=x@m.w.T
            v,states[i],a,b=wp.amplify(o,states[i],r,True)
            e,d,g=wp.scores(v,wp.encode(x));ee[i]+=e;yy[i]+=d;gains[i].append(g);wallet[i].append([p,a+b])
        if j+1 in (1,8,16,32,64,96):
            residence.append(dict(reads=j+1,cumulative_rms=np.sqrt(ee/yy).tolist(),
                mean_cost_fj_mac=[float(np.asarray(rr).sum()/len(rr)*1000/4096) for rr in wallet],
                latest_min_gain_db=[v[-1] for v in gains]))
    price=[]
    for m,rc in zip(stages,wallet):
        v=np.asarray(rc);p=(v[0,0]+95*v[1:,0].mean())/96;a=v[:,1].mean()
        price.append(dict(pump_fj_mac=p*1000/4096,amp_ASE_fj_mac=a*1000/4096,total_fj_mac=(a+p)*1000/4096,
                          fresh_direct_total_fj_mac=(a+v[0,0]*(1-m.u**2))*1000/4096))
    return dict(config=dict(epi2_pj=epi,sections=sections,program_amp=scale,seed=seed,kind=kind,kerr_mismatch=mis,native_phase=code,
                  loss_per_section_transition_db=loss,rk_steps=steps,other=c),rms_through_each_stage=np.sqrt(ee/yy).tolist(),
                  minima_dB=[min(g) for g in gains],per_stage_cost=price,independent_vectors=2*calls,residence=residence)
if __name__=='__main__':
    with (HERE/'fwm-port.jsonl').open('w') as dst:
        for k,seed in [('dense',541),('aligned',918),('identity',1799),('dense',8289)]:
            for epi,sec,scale in [(1.,3,1.10),(3.,3,1.10),(8.1923,3,1.10),(1.,3,1.036),(1.,1,1.)]:
                with np.errstate(over='raise',invalid='raise'):
                    try:r=evaluate(epi,sec,scale,seed,k)
                    except FloatingPointError:
                        try:r=evaluate(epi,sec,scale,seed,k,steps=72)
                        except FloatingPointError:
                            r=dict(status='numerically unresolved',epi2_pj=epi,kind=k,seed=seed,sections=sec,
                                   reason='Uncompensated high-crest propagation overflowed at 24 and 72 RK steps.')
                dst.write(json.dumps(r,allow_nan=False)+'\n');dst.flush()
