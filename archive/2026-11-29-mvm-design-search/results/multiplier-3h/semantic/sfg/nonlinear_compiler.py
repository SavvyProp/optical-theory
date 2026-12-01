"""Anderson and depleted-field calibration for low-energy repeated SFG reads."""
import argparse,json
from math import sqrt,pi
import numpy as np
from packed_lanes import work,schedule
from coherent_core_visits import RepeatRead
from serial_terminal import design
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,SOA,sampled_noise
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def iterate(init,w,fn,passes,depth,trust=2.,damp=.8):
    c=init.copy();hist=[];cs=[];rs=[];calls=0;eye=np.eye(1);best=np.inf
    for i in range(passes+1):
        z=fn(c);calls+=1;res=w-z;e=relative(z,w);hist.append(e)
        if e<best:best=e;win=c.copy()
        if i==passes or e<2e-6:break
        if e>1.4*best:
            c=.75*win+.25*c;cs=[];rs=[];continue
        cs.append(c.copy());rs.append(res.copy());trial=damp*res
        if depth and len(cs)>1:
            dc=np.diff(np.stack(cs[-depth-1:]),axis=0);dr=np.diff(np.stack(rs[-depth-1:]),axis=0)
            xx=dr.reshape(len(dr),-1).T;vec=res.ravel()
            a=np.vstack((xx.real,xx.imag));y=np.r_[vec.real,vec.imag]
            gamma=np.linalg.lstsq(a,y,rcond=3e-6)[0]
            step=trial-np.tensordot(gamma,dc+damp*dr,axes=1)
            radius=trust*np.linalg.norm(trial)
            trial=step*min(1.,radius/max(np.linalg.norm(step),1e-20))
        c=c+trial
    return win,hist,calls

def test(n,k,l,db,bright,seed,r,d,loss,frames,depleted_iters,anderson_depth,base_iters=20,cols=24,terminal_target=.55,terminal_passes=3,fit_mode="ensemble",moment_factor=1.):
    amp=10**(db/10);slope=4.;dev=RepeatRead(r,[loss]*3);up=16
    u,c=design(l,terminal_target,terminal_passes,.25,.08,.25,.3);a=sum(c)/sqrt(2*l);rw=c*sqrt(2*l)/a
    tr=10**(-.4*(d>1)/10);g=amp*a*a*tr;pp=bright*sqrt(tr)/d
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@ws[0].T;v=t@ws[1].T
    def program(b):return dev.scale_program(schedule(b,k,l,slope,g,0.))
    def propagate(p,x,typ):return work(p,x,slope,g,up,0.,1.5,typ,guard=1.,taploss=.3,device=dev,terminal_weights=rw,port_photons=pp)
    trng=np.random.default_rng(n+38111)
    dct=np.sqrt(2)*np.cos(pi*np.outer(np.arange(n),np.arange(n)+.5)/n);dct[0]/=sqrt(2)
    training=np.concatenate([dct[:,trng.permutation(n)]*trng.choice([-1.,1.],size=n) for _ in range(frames)])
    np.testing.assert_allclose(training.T@training/len(training),np.eye(n),atol=1e-11)
    def fit(w):
        eye=np.eye(n)
        c,h,calls=iterate(w.astype(complex),w,lambda b:propagate(program(b),eye,'rotation')[0].T,base_iters,anderson_depth)
        results=[(program(c),h,calls)]
        if depleted_iters:
            def model(b):
                if fit_mode=='ensemble':
                    y=propagate(program(b),training,'depleted')[0];return y.T@training/len(training)
                from moment_closure import MeanPulse
                moment=MeanPulse(r,[loss]*3,moment_factor)
                return work(program(b),eye,slope,g,up,0.,1.5,'mean',guard=1.,taploss=.3,device=moment,terminal_weights=rw,port_photons=pp)[0].T
            c,q,it=iterate(c,w,model,depleted_iters,min(3,anderson_depth),trust=1.6,damp=.7)
            results.append((program(c),q,it))
        return results
    A,B=map(fit,ws);report=[]
    for idx in range(len(A)):
        p,h,ii=A[idx];q,h2,ii2=B[idx];y,wp,_=propagate(p,x,'depleted');zp=propagate(q,y,'depleted')[0]
        nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));s=sqrt(PORT_PHOTONS/bright)
        zn=propagate(q,y+sampled_noise(nr,y.shape,amp)*s,'depleted')[0]+sampled_noise(nr,y.shape,amp)*s
        ampwall=n*bright*PHOTON_PJ*(1-1/amp)/SOA;fixed=sum(u*u)/.032
        def quote(change):
            events=(MVMCall(i,n*n,ampwall,(PumpRead('W',i if change else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17))
            return evaluate(events,{'W':ReturnPath(.8+(r-1)*loss),'end':ReturnPath(.8+(terminal_passes-1)*.3)})
        fr=quote(1);rep=quote(0)
        extra=wp/.25*1000/n**2*(d-1)*(1-.99*10**(-(.25+(r-1)*loss)/10))
        report.append(dict(compiler='rotation' if not idx else fit_mode,history=[h,h2],calls=[ii,ii2],
                           pair_det=relative(zp,v),single_det=relative(y,t),pair_noisy=relative(zn,v),
                           single_expected=np.sqrt((np.sum(abs(y-t)**2)+(amp-1)/bright*y.size)/np.sum(abs(t)**2)),
                           freshW_fj=fr['wall_fj_per_mac']+extra,same17_fj=rep['wall_fj_per_mac']+extra,weight_pj=wp))
    return dict(width=n,k=k,lanes=l,gain_db=db,brightness=bright,seed=seed,physical_reads=r,coherent_copies=d,
                inner_hop_loss_db=loss,anderson_depth=anderson_depth,independent_sign_dct_frames=frames,
                training_columns=(frames*n if fit_mode=='ensemble' else 0),held_out_columns=cols,terminal_target=terminal_target,terminal_passes=terminal_passes,fit_mode=fit_mode,moment_factor=moment_factor,depleted_rounds=depleted_iters,reference_rounds=base_iters,results=report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=48);p.add_argument('--seeds',nargs='+',type=int,default=[101,117,261126]);p.add_argument('--frames',type=int,default=1)
    p.add_argument('--r',nargs='+',type=int,default=[1,2,3]);p.add_argument('--copies',nargs='+',type=int,default=[1,4]);p.add_argument('--depleted',type=int,default=5);p.add_argument('--base',type=int,default=20);s=p.parse_args()
    for seed in s.seeds:
        for r in s.r:
            for d in s.copies:
                print(json.dumps(test(s.width,2,2,25,100000,seed,r,d,.05,s.frames,s.depleted,5,s.base),allow_nan=False),flush=True)
