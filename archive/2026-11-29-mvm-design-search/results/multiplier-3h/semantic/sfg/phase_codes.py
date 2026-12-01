"""Fixed-grid input/output phases to redistribute coherent peaks of hard dense operators."""
import argparse,json
from math import sqrt,pi
import numpy as np
from packed_lanes import work,schedule,solve
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,SOA,COUPLING,sampled_noise
from grouped_circular_stress import to_time
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def bank_phases(n,number,rng,kind='diagonal'):
    code=[]
    for z in range(number):
        if z==0:
            li=np.eye(n,dtype=complex);lo=li
        else:
            a,b=np.exp(2j*pi*rng.random((2,n)))
            if kind=='diagonal':li=np.diag(a);lo=np.diag(b)
            else:
                c,d=np.exp(2j*pi*rng.random((2,n)))
                f=np.fft.fft(np.eye(n),axis=0)/sqrt(n)
                li=(a[:,None]*f)*c;lo=(b[:,None]*f)*d
        code.append((li,lo))
    return code

def example(n,k,l,db,seed,profile,ncodes,choose='peak',kind='diagonal',edge=1.5,guard=1.,up=20,cols=24,alpha=.7):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='correlated':ws=ws*(1-alpha)+ws[:,:1,:]*alpha;ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='identical':ws=np.broadcast_to(ws[:,:1,:],ws.shape).copy()
    if profile=='orthogonal':ws=np.array([np.linalg.qr(w)[0] for w in ws])
    if profile=='complex':
        ws=ws+1j*rng.normal(size=(2,n,n))/sqrt(n);ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@ws[0].T;v=t@ws[1].T
    g=10**(db/10);slope=4.
    code=bank_phases(n,ncodes,np.random.default_rng(99137+n),kind)
    def compile(w):
        scores=[]
        for u,o in code:
            internal=o.conj().T@w@u.conj().T
            prog=schedule(internal,k,l,slope,g,0.)
            peaks=[COUPLING*sqrt(slope)*np.max(abs(to_time(tones,n*up))) for p,_,_ in prog for tones in p]
            if choose=='peak':s=max(peaks)
            elif choose=='fourth':s=np.mean(np.array(peaks)**4)**.25
            else:
                pred=work(prog,np.eye(n),slope,g,up,0.,edge,'rotation',guard=guard,taploss=.3)[0].T
                s=relative(pred,internal)
            scores.append(float(s))
        idx=int(np.argmin(scores));u,o=code[idx];wi=o.conj().T@w@u.conj().T
        p,h=solve(wi,k,l,slope,g,0.,edge,up,14,guard=guard,taploss=.3)
        return u,o,p,idx,min(h),scores[0],scores[idx]
    first,second=map(compile,ws)
    def run(pr,y):
        u,o,p=pr[:3]
        internal,opt,_=work(p,y@u.T,slope,g,up,0.,edge,'depleted',guard=guard,taploss=.3)
        return internal@o.T,opt
    y,opt=run(first,x);z=run(second,y)[0]
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]))
    zn=run(second,y+sampled_noise(nr,y.shape,g))[0]+sampled_noise(nr,y.shape,g)
    signal=n*PORT_PHOTONS*PHOTON_PJ*(1-1/g)/SOA
    quote=evaluate((MVMCall(i,n*n,signal,(PumpRead('W',0,opt,.99),)) for i in range(17)),{'W':ReturnPath(.8)})
    return dict(width=n,branches=k,lanes=l,db=db,seed=seed,profile=profile,shared_row_fraction=alpha,
                codebook=ncodes,code_type=kind,criterion=choose,selected=[first[3],second[3]],basis=[first[4],second[4]],
                untreated_scores=[first[5],second[5]],selected_scores=[first[6],second[6]],
                spectral_norms=[np.linalg.norm(w,2) for w in ws],pair_noisy=relative(zn,v),pair_det=relative(z,v),
                single_det=relative(y,t),single_expected=np.sqrt((np.sum(abs(y-t)**2)+(g-1)/PORT_PHOTONS*y.size)/np.sum(abs(t)**2)),
                fresh_fj=quote['fresh_wall_fj_per_mac'],same17_fj=quote['wall_fj_per_mac'],
                ideal_unitaries=True,extra_code_loss_assumed_db=0.,input_rms=float(np.sqrt(np.mean(x**2))),
                first_target_rms=float(np.sqrt(np.mean(abs(t)**2))),pair_target_rms=float(np.sqrt(np.mean(abs(v)**2))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=48);p.add_argument('--branches',type=int,default=2);p.add_argument('--lanes',type=int,default=3)
    p.add_argument('--gains',nargs='+',type=float,default=[22,24]);p.add_argument('--seeds',nargs='+',type=int,default=[101,117,159]);p.add_argument('--profiles',nargs='+',default=['dense','correlated','identical'])
    p.add_argument('--codes',nargs='+',type=int,default=[1,8]);p.add_argument('--kinds',nargs='+',default=['diagonal','fourier']);p.add_argument('--criterion',default='peak');p.add_argument('--alpha',type=float,default=.7);a=p.parse_args()
    for db in a.gains:
        for seed in a.seeds:
            for prof in a.profiles:
                for nc in a.codes:
                    for kind in (['diagonal'] if nc==1 else a.kinds):
                        print(json.dumps(example(a.width,a.branches,a.lanes,db,seed,prof,nc,a.criterion,kind,alpha=a.alpha),allow_nan=False),flush=True)
