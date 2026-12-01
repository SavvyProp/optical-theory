"""Use two optical input intensities and a signed combiner to cancel leading SFG depletion."""
import json,math
import numpy as np
from ordinary_diagonals import layout,flow
from nonlinear_compiler import iterate
from serial_terminal import design
from inverse_program import PORT_PHOTONS,PHOTON_PJ,SOA,relative,sampled_noise
from resident_pump_energy import evaluate,MVMCall,PumpRead,ReturnPath
from math import sqrt

def geometry(mode,d,low,depth):
    if d==1:return np.ones(1),np.ones(1),1.
    if mode=='equal':return np.full(d,1/d),np.full(d,1/sqrt(d)),1.
    m=d-1;h=np.r_[np.full(m,low/m),1-low]
    ratio=depth*(low/(1-low))**1.5/m
    o=np.r_[np.full(m,1/sqrt(m)), -ratio]/sqrt(1+ratio*ratio)
    alpha=np.sqrt(h)@o
    if alpha<=0:raise ValueError('non-positive linear overlap')
    return h,o,alpha

def model(n,k,l,db,br,seed,profile,mode,d,low=.65,depth=1.,local=.3,cols=20):
    inp,pick,alpha=geometry(mode,d,low,depth)
    ga=10**(db/10);u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);tr=c.sum()/sqrt(l);rw=c*sqrt(l)/tr;g=ga*tr**2*alpha**2
    fixed=sum(u*u)/.032;slope=4.;rng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    w=rng.normal(size=(2,n,n));w/=np.linalg.norm(w,axis=2,keepdims=True)
    if profile=='correlated':w=.3*w+.7*w[:,:1,:];w/=np.linalg.norm(w,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));desired=x@w[0].T@w[1].T
    def fit(v):
        mk=lambda a:layout(a,k,l,g,slope)
        vshape,h,_=iterate(v.astype(complex),v,lambda a:flow(mk(a),np.eye(n),g,slope,rw,br,'rotation')[0].T,15,4)
        return mk(vshape),min(h)
    a,e=fit(w[0]);b,e2=fit(w[1])
    def gen(p,x,phot):
        ans=np.zeros_like(x,dtype=complex);energy=0.
        for frac in np.unique(inp):
            weight=np.sum(pick[inp==frac])*sqrt(frac)/alpha
            y,energy,_=flow(p,x,g,slope,rw,phot*frac,'depleted')
            ans+=weight*y
        return ans,energy
    y,wp=gen(a,x,br);z,_=gen(b,y,br)
    nr=np.random.default_rng(seed+847);sf=sqrt(PORT_PHOTONS/br);noise0=sampled_noise(nr,y.shape,ga)*sf
    zn=gen(b,y+noise0,br)[0]+sampled_noise(nr,y.shape,ga)*sf
    sig=n*br*PHOTON_PJ*(1-1/ga)/SOA
    end=evaluate((MVMCall(i,n*n,sig,(PumpRead('end',0,fixed,1.),)) for i in range(17)),{'end':ReturnPath(1.4)})['wall_fj_per_mac']
    within=.99*10**(-local/10);outside=.99*10**(-.8/10);eff=wp/.25*1000/(n*n)
    return dict(n=n,k=k,l=l,db=db,brightness=br,seed=seed,profile=profile,mode=mode,copies=d,low_energy_share=low,compensation_fraction=depth,
                input_power=inp.tolist(),read_field=pick.tolist(),coherent_collection_power=alpha*alpha,
                normalized_cubic_coefficient=float((np.power(inp,1.5)@pick)/alpha),single_core_fit=[e,e2],det_pair=relative(z,desired),
                noisy_pair=relative(zn,desired),weight_pj=wp,fresh_W_fj=end+eff*(1+(d-1)*(1-within)),same17_fj=end+eff*((1+16*(1-outside))/17+(d-1)*(1-within)),
                teeth=l*(2*n-1),span_thz=((3*l-1)*n-2)*.025,compute_visits=d*sum(len(ss) for ss,_ in a),terminal_visits=3*l,nominal_guides=k+1,
                return_note='Equal-energy repeated physical masks within one vector use .3 dB loop and 99% nominal matched power; cross-vector loop .8 dB. Full waveform qualification separately required.')
if __name__=='__main__':
    for n,k,l in [(48,2,2),(32,2,2)]:
        for prof in ['dense','correlated']:
            for seed in [101,159]:
                for mode,d,s,h in [('single',1,1.,0.),('equal',2,.5,0.),('equal',4,.5,0.),('equal',8,.5,0.),('signed',4,.45,.5),('signed',4,.45,1.),('signed',8,.6,1.),('signed',8,.6,.5)]:
                    for db in [24,26]:
                        print(json.dumps(model(n,k,l,db,100000,seed,prof,mode,d,s,h),allow_nan=False),flush=True)
