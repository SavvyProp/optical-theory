"""Blind linear pump compiler with once-trained scalar or slot pre-emphasis."""
import argparse,json
from math import sqrt,pi
import numpy as np
from scipy.optimize import least_squares
from packed_lanes import schedule,work
from serial_terminal import design
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,SOA,sampled_noise
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def trial(n,k,l,db,bright,train_seeds,test_seeds,form,eta=.55,tm=3,preloss=.8,traincols=5,cols=16):
    g=10**(db/10);u,c=design(l,eta,tm,.25,.08,.25,.3);a=c.sum()/sqrt(2*l);gg=g*a*a;rw=c*sqrt(2*l)/a
    fixed=sum(u*u)/.032;up=max(16,4*l)
    def stimuli(seed,num,prof):
        rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
        if prof=='correlated':
            ws=ws*.3+ws[:,:1,:]*.7;ws/=np.linalg.norm(ws,axis=2,keepdims=True)
        x=rng.uniform(-sqrt(3),sqrt(3),(num,n));return ws,x
    def pump(w):return schedule(w,k,l,4.,gg,0.)
    def program(p,params):
        out=[]
        for seq,offset,end in p:
            t=(np.arange(len(seq))+.5)/len(seq)*2-1
            if form=='none':scale=1.
            elif form=='scalar':scale=np.exp(params[0])
            else:scale=np.exp(params[0]+params[1]*t+params[2]*(1.5*t*t-.5))
            out.append((seq*scale if np.isscalar(scale) else seq*scale[:,None],offset,end))
        return out
    def wave(p,x):
        return work(p,x,4.,gg,up,0.,1.5,'depleted',guard=1.,taploss=.3,terminal_weights=rw,port_photons=bright)
    train=[]
    for s in train_seeds:
        ws,x=stimuli(s,traincols,'dense')
        for w in ws:
            train.append((pump(w),x,x@w.T))
    count={'calls':0}
    def residual(z):
        count['calls']+=1;v=[]
        for p,x,t in train:
            e=(wave(program(p,z),x)[0]-t).ravel()
            v.extend([e.real,e.imag])
        return np.concatenate(v)
    dims=3 if form=='slots' else 1
    coef=least_squares(residual,np.zeros(dims),max_nfev=16,diff_step=1e-4,bounds=(-1.,1.)).x if form!='none' else np.zeros(1)
    data=[];amp=n*bright*PHOTON_PJ*(1-1/g)/SOA;trans=10**(-preloss/10)
    for seed in test_seeds:
        for prof in ['dense','correlated']:
            ws,x=stimuli(seed,cols,prof);t=x@ws[0].T;v=t@ws[1].T
            p,q=[program(pump(w),coef) for w in ws]
            y,wp,_=wave(p,x);z=wave(q,y)[0];nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));ns=sqrt(PORT_PHOTONS/bright)
            zn=wave(q,y+sampled_noise(nr,y.shape,g)*ns)[0]+sampled_noise(nr,y.shape,g)*ns
            def cost(change):
                jobs=(MVMCall(i,n*n,amp,(PumpRead('W',i if change else 0,wp/trans,.99),PumpRead('fixed',0,fixed,1.))) for i in range(17))
                # Here every programmed weight injection and top-up passes the same preprocessing network.
                return evaluate(jobs,{'W':ReturnPath(.8),'fixed':ReturnPath(.8+.3*(tm-1))})
            fresh=cost(1);repeat=cost(0)
            data.append(dict(seed=seed,profile=prof,pair_det=relative(z,v),pair_noisy=relative(zn,v),
                             single_expected=np.sqrt((np.sum(abs(y-t)**2)+(g-1)/bright*y.size)/np.sum(abs(t)**2)),
                             fresh_W_shared_terminal_fj=fresh['wall_fj_per_mac'],same17_fj=repeat['wall_fj_per_mac']))
    return dict(width=n,branches=k,lanes=l,gain_db=db,brightness=bright,static_response=form,static_params=coef.tolist(),
                offline_fit_full_device_calls=count['calls'],reference_seeds=train_seeds,test_seeds=test_seeds,
                hypothesized_weight_preprocessor_loss_db=preloss,per_new_matrix_nonlinear_fit_steps=0,results=data,
                weight_interface='Accepts uncorrected linear cyclic-diagonal Fourier weights; raw column-comb reordering and temporal DFT need optical preprocessing or appropriately formatted supplied weights.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--widths',nargs='+',type=int,default=[24,48,64]);ap.add_argument('--gains',nargs='+',type=int,default=[24,25,26])
    ap.add_argument('--bright',type=int,default=100000);ap.add_argument('--forms',nargs='+',default=['none','scalar','slots']);a=ap.parse_args()
    for n in a.widths:
        for g in a.gains:
            for f in a.forms:
                print(json.dumps(trial(n,2,2,g,a.bright,[314,592,652],[101,117,159,211],f),allow_nan=False),flush=True)
