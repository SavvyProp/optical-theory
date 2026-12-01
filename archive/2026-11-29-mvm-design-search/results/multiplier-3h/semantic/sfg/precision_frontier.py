"""Adaptive optical brightness, gain and dilution design against explicit field error targets."""
import json,math,datetime,random,signal
from math import sqrt
from pathlib import Path
import numpy as np
from ordinary_diagonals import layout,flow
from nonlinear_compiler import iterate
from serial_terminal import design
from inverse_program import PHOTON_PJ,PUMP_PHOTON_FJ,PORT_PHOTONS,SOA,relative,sampled_noise

def trial(n,k,l,db,br,sl,dil,seed,cols=14):
    g0=10**(db/10);u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);al=sum(c)/sqrt(l);rw=c*sqrt(l)/al
    # The 2-way bank of temporal splitters and a physical recombiner add
    # a 0.4 dB complete route for the multiple-copy experiment.
    transit=10**(-.4*(dil>1)/10);g=g0*al**2*transit
    nr=np.random.default_rng(np.random.SeedSequence([seed,n]));w=nr.normal(size=(2,n,n));w/=np.linalg.norm(w,axis=2,keepdims=True)
    x=nr.uniform(-sqrt(3),sqrt(3),(cols,n));ref=x@w[0].T@w[1].T
    def fit(w0):
        mk=lambda v:layout(v,k,l,g,sl)
        a,h,_=iterate(w0.astype(complex),w0,lambda a:flow(mk(a),np.eye(n),g,sl,rw,br,'rotation',up=18)[0].T,13,3)
        return mk(a),min(h)
    a,e=fit(w[0]);b,e2=fit(w[1]);sub=br*sqrt(transit)/dil
    y,wp,_=flow(a,x,g,sl,rw,sub,'depleted',up=18);z=flow(b,y,g,sl,rw,sub,'depleted',up=18)[0]
    sn=sqrt(PORT_PHOTONS/br);nn=np.random.default_rng(seed+9643)
    zn=flow(b,y+sampled_noise(nn,y.shape,g0)*sn,g,sl,rw,sub,'depleted',up=18)[0]+sampled_noise(nn,y.shape,g0)*sn
    ff=sum(u*u)/.032;sig=n*br*PHOTON_PJ*(1-1/g0)/SOA
    fixed=ff/.25*(1+16*(1-10**(-1.4/10)))/17;inner=(1-.99*10**(-.3/10))*(dil-1);outer=(1+16*(1-.99*10**(-.8/10)))/17
    depth=math.ceil(n/(k*l));guard=40*(1+(depth-1)/n);replicas=math.ceil(depth*dil*(guard+12)/1000)
    return dict(n=n,k=k,l=l,db=db,port_photons=br,compute_slope=sl,terminal_slope=4.,copies=dil,brightness_each_copy=sub,seed=seed,
                strong_fit=[e,e2],noise_floor_pair_orthogonal=np.sqrt(2*(g0-1)/br),deterministic_pair=relative(z,ref),field_pair=relative(zn,ref),
                freshW_fj=(sig+fixed+wp/.25*(1+inner))*1000/n**2,same17_fj=(sig+fixed+wp/.25*(outer+inner))*1000/n**2,
                optical_signal_amp_fj_only=sig*1000/n**2,weight_pj_per_copy=wp,source_teeth=l*(2*n-1),span_thz=((3*l-1)*n-2)*.025,
                compute_visits=sum(len(p) for p,_ in a)*dil,terminal_visits=3*l,unit_compute_guides=k,
                sustained_1GHz_nonlinear_guides_duty_lower_bound=k*replicas+1,closed_time_calendar_verified_for_D_copies=False)
if __name__=='__main__':
    D=Path(__file__).resolve().parent;fn=D/'precision-frontier.jsonl';deadline=datetime.datetime.fromisoformat(json.loads((D.parents[1]/'campaign.json').read_text())['deadline_utc'])
    a=[json.loads(l) for l in fn.open()] if fn.exists() else [];rng=random.Random(361126)
    widths=[(48,2,2),(48,3,2),(64,4,1),(72,6,1),(32,2,2)]
    knobs=dict(db=[20,21,22,23,24,25,26,27,28,29,30,31,32],br=[50000,100000,200000,400000,800000,1500000,3000000],
               sl=[.25,.5,1.,2.,4.],dil=[1,2,4,8,16])
    def timeout(*_):raise TimeoutError
    signal.signal(signal.SIGALRM,timeout)
    while datetime.datetime.now(datetime.timezone.utc)<deadline:
        target=rng.choice([.1,.07,.05,.03,.02]);pp=None
        pool=[v for v in a if 'field_pair' in v]
        if pool and rng.random()<.78:
            qual=sorted(pool,key=lambda q:np.log(max(.001,q['same17_fj']))+max(0.,q['field_pair']/target-1)*6.)
            pp=rng.choice(qual[:max(2,len(qual)//7)]);geom=(pp['n'],pp['k'],pp['l']);args=dict(db=pp['db'],br=pp['port_photons'],sl=pp['compute_slope'],dil=pp['copies'])
            if rng.random()<.2:geom=rng.choice(widths)
            for key in rng.sample(list(knobs),rng.choice([1,2,3])):args[key]=rng.choice(knobs[key])
        else:
            geom=rng.choice(widths);args={key:rng.choice(v) for key,v in knobs.items()}
        sd=rng.randrange(2**30)
        try:
            signal.alarm(40);r=trial(*geom,**args,seed=sd)
        except (AssertionError,ValueError,RuntimeError,TimeoutError,ArithmeticError) as ex:r=dict(error=str(ex),geometry=geom,parameters=args,seed=sd)
        finally:signal.alarm(0)
        if datetime.datetime.now(datetime.timezone.utc)>deadline:break
        r.update(id=len(a),parent=(pp['id'] if pp else None),objective_pair_rms=target,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        with fn.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
        a.append(r)
