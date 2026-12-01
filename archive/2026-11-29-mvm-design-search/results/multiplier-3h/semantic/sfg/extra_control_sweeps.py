"""Overspecify ordinary-diagonal SFG controls with overlapping consecutive Fourier sweeps."""
import argparse,json
from math import sqrt,pi
import numpy as np
import torch
from ordinary_diagonals import flow
from packed_lanes import tap_guard
from serial_terminal import design
from inverse_program import relative,PORT_PHOTONS,PUMP_PHOTON_FJ,PHOTON_PJ,SOA,COUPLING,sampled_noise
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate
torch.set_num_threads(1)
def pattern(w,k,l,g,sweeps):
    n=len(w);slots=n//(k*l)
    if n%(k*l):raise ValueError('This optimizer uses equal physical banks')
    length=slots*sweeps;d=np.arange(2*n-1);s=np.arange(n);tab=np.zeros((len(d),n),complex);r,i=np.indices((n,n));tab[r-i+n-1,i]=w
    wave=np.fft.ifft(tab,axis=1).T*np.exp(2j*pi*np.outer(s,d)/n);out=np.empty((k,length,l,len(d)),complex);ends=[]
    for b in range(k):
        es=[]
        for lane in range(l):
            base=(b*l+lane)*slots;ii=(base+np.arange(length))%n;es.append(int(ii[-1]))
            out[b,:,lane]=wave[ii]*10**((.4*np.arange(length)+.5*(length-1-np.arange(length)))/20)[:,None]*sqrt(l)*k/(sqrt(g)*sweeps)
        ends.append(es)
    return out,ends
def compile(w,k,l,g,rw,sweeps,evals,regularize,up=16):
    n=len(w);ns=n*up;raw=2*n-1;initial,ends=pattern(w,k,l,g,sweeps);length=initial.shape[1]
    if length>n:raise ValueError('Single continuation guard exceeded one full native period')
    q=torch.nn.Parameter(torch.from_numpy(initial.copy()));wt=torch.from_numpy(w.T.astype(complex))
    ix=np.arange(n);base=np.exp(2j*pi*np.outer(ix,np.arange(ns))/ns)/sqrt(k)
    inp=torch.from_numpy(tap_guard(base,length-1,up,1.5,0.,.3))
    gap=torch.zeros((3*n-raw,),dtype=torch.complex128)
    outputs=[torch.from_numpy(np.arange(n)+3*lj*n+n-1) for lj in range(l)]
    ph=[[torch.from_numpy(np.exp(-2j*pi*(ix+3*lane*n+n-1)*end/n))*rw[lane]/sqrt(k*l) for lane,end in enumerate(es)] for es in ends]
    def combine(lanes):
        if l==1:return lanes[0]
        pieces=[]
        for j in range(l):
            if j:pieces.append(gap)
            pieces.append(lanes[j])
        return torch.cat(pieces)
    def forward():
        total=torch.zeros_like(wt)
        for j in range(k):
            dat=inp.clone();idl=torch.zeros_like(dat)
            for jj in range(length):
                p=torch.fft.ifft(combine(q[j,jj]),n=ns)*ns;p=torch.cat((p,p[:(length-1)*up]))
                at=p.abs();v=p*torch.sinc(at/pi)
                dat,idl=dat*torch.cos(at)-v.conj()*idl,dat*v+idl*torch.cos(at)
                if jj+1<length:
                    dat=dat*10**(-.4/20)
                    idl=torch.nn.functional.pad(idl[:,up:],(0,up))*10**(-.5/20)
            spec=torch.fft.fft(idl[:,:ns],dim=1)/ns
            for lane in range(l):total=total+spec[:,outputs[lane]]*ph[j][lane]
        return total*sqrt(g)
    initial_norm=float(torch.sum(abs(q.detach())**2));den=float(torch.sum(abs(wt)**2))
    opt=torch.optim.LBFGS([q],lr=.6,max_iter=evals,max_eval=evals+12,tolerance_change=1e-12,history_size=7,line_search_fn='strong_wolfe');hist=[]
    def closure():
        opt.zero_grad();z=forward();loss=torch.sum(abs(z-wt)**2)/den;power=torch.sum(abs(q)**2)/initial_norm
        val=loss+regularize*power;val.backward();hist.append([float(loss.detach()),float(power.detach())]);return val
    opt.step(closure)
    final=q.detach().numpy();a=float(np.sqrt(np.sum(abs(forward().detach().numpy()-w.T)**2)/den))
    seq=[]
    for j in range(k):
        rw0=np.zeros((length,(l-1)*3*n+2*n-1),complex)
        for lane in range(l):rw0[:,3*n*lane:3*n*lane+raw]=final[j,:,lane]/(2*COUPLING)
        seq.append((rw0,ends[j]))
    # Cross-check torch and independent NumPy native transfer before scoring.
    np.testing.assert_allclose(flow(seq,np.eye(n),g,4.,rw,PORT_PHOTONS,'rotation',up=up)[0],forward().detach().numpy(),rtol=1e-8,atol=1e-8)
    return seq,a,hist
def test(n,k,l,db,bright,seed,sweeps,iters,reg,profile):
    amp=10**(db/10);u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);a=c.sum()/sqrt(l);rw=c*sqrt(l)/a;g=amp*a*a
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='correlated':ws=ws*.3+ws[:,:1,:]*.7;ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(16,n));t=x@ws[0].T;v=t@ws[1].T
    p,e,h=compile(ws[0],k,l,g,rw,sweeps,iters,reg);q,e2,h2=compile(ws[1],k,l,g,rw,sweeps,iters,reg)
    y,wp,_=flow(p,x,g,4.,rw,bright,'depleted');z=flow(q,y,g,4.,rw,bright,'depleted')[0];nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));ss=sqrt(PORT_PHOTONS/bright)
    zn=flow(q,y+sampled_noise(nr,y.shape,amp)*ss,g,4.,rw,bright,'depleted')[0]+sampled_noise(nr,y.shape,amp)*ss
    fixed=sum(u*u)/.032;ampwall=n*bright*PHOTON_PJ*(1-1/amp)/SOA
    def quote(f):
        s=(MVMCall(i,n*n,ampwall,(PumpRead('W',i if f else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17))
        return evaluate(s,{'W':ReturnPath(.8),'end':ReturnPath(1.4)})
    cold=quote(1);res=quote(0)
    return dict(width=n,k=k,lanes=l,db=db,brightness=bright,seed=seed,profile=profile,independent_mask_sweeps=sweeps,
                training_iterations=iters,regularizer=reg,optimizer_evaluations=[len(h),len(h2)],start_basis=[sqrt(h[0][0]),sqrt(h2[0][0])],final_basis=[e,e2],
                optimized_power_ratio_to_initial=[h[-1][1],h2[-1][1]],singular_values=[np.linalg.norm(w,2) for w in ws],
                pair_deterministic=relative(z,v),pair_noisy=relative(zn,v),weight_opt_pj=wp,
                freshW_fj=cold['wall_fj_per_mac'],same17_fj=res['wall_fj_per_mac'],active_teeth=(2*n-1)*l,
                physical_compute_visits=sum(len(p0) for p0,_ in p),compute_guides=k,terminal_visits=3*l,
                active_weight_complex_controls=n*sweeps*(2*n-1),independent_user_weights=n*n)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--widths',nargs='+',type=int,default=[24,48]);p.add_argument('--seeds',nargs='+',type=int,default=[101,117]);p.add_argument('--iters',type=int,default=32);p.add_argument('--reg',type=float,default=.002);a=p.parse_args()
    for n in a.widths:
        for seed in a.seeds:
            for typ in ['correlated','dense']:
                for sweeps in [1,2,3]:
                    print(json.dumps(test(n,2,2,25,100000,seed,sweeps,a.iters,a.reg,typ),allow_nan=False),flush=True)
