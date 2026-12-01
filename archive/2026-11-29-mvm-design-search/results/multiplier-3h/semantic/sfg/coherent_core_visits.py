"""Hold each weight mask for several coherent physical reads before changing it."""
import argparse,json
from math import pi,sqrt
import numpy as np
from packed_lanes import schedule,work
from serial_terminal import design
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,COUPLING,SOA,sampled_noise
from grouped_circular_stress import depleted
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

class RepeatRead:
    def __init__(self,repeat,loss,phase=0.,phase_unmodeled=False):
        self.r=repeat;self.loss=loss;self.phase=phase;self.unknown=phase_unmodeled
        self.ta,self.ti,self.tp=10**(-np.asarray(loss)/20)
    def __call__(self,d,p,c,slope,mode):
        turn=self.phase if (mode=='depleted' or not self.unknown) else 0.
        for j in range(self.r):
            if mode=='depleted':
                dd,cc=depleted(d,p,c,slope,12)
                if j+1<self.r:
                    pp,swap=depleted(np.broadcast_to(p,d.shape),d,c,slope,12)
                    np.testing.assert_allclose(cc,swap,rtol=1e-9,atol=1e-8)
                    p=pp
                d,c=dd,cc
            elif mode=='rotation':
                theta=COUPLING*sqrt(slope)*abs(p);z=COUPLING*sqrt(slope)*p*np.sinc(theta/pi)
                d,c=np.cos(theta)*d-z.conj()*c,z*d+np.cos(theta)*c
            else:c+=COUPLING*sqrt(slope)*d*p
            if j+1<self.r:d=d*self.ta;c=c*self.ti;p=p*self.tp*np.exp(1j*turn)
        return d,c
    def scale_program(self,prog):
        h=sum((self.ta*self.tp)**j*self.ti**(self.r-1-j) for j in range(self.r))
        ret=[]
        for seq,offset,end in prog:
            j=np.arange(len(seq));fac=10**((self.r-1)*(self.loss[0]*j+self.loss[1]*(len(seq)-1-j))/20)/h
            ret.append((seq*fac[:,None],offset,end))
        return ret

def test(n,k,l,db,bright,seed,r,loss,phase=0.,phase_unknown=False,terminal_eta=.55,term_passes=3,cols=16,outer=12,copies=1,copy_path_db=0.,copy_pump_return_db=.2):
    amp=10**(db/10);slope=4.;dev=RepeatRead(r,loss,phase,phase_unknown);up=max(16,4*l)
    u,c=design(l,terminal_eta,term_passes,.25,.08,.25,.3)
    a=sum(c)/sqrt(2*l);rw=c*sqrt(2*l)/a;copy_trans=10**(-copy_path_db/10)
    g=amp*a*a*copy_trans;fixed=sum(u*u)/.032
    data_per_copy=bright*sqrt(copy_trans)/copies
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@ws[0].T;v=t@ws[1].T
    def run(p,x,mode):
        return work(p,x,slope,g,up,0.,1.5,mode,guard=1.,taploss=.3,device=dev,terminal_weights=rw,port_photons=data_per_copy)
    def fit(w):
        pred=w.astype(complex).copy();best=np.inf
        for j in range(outer+1):
            p=dev.scale_program(schedule(pred,k,l,slope,g,0.))
            z=run(p,np.eye(n),'rotation')[0].T;e=relative(z,w)
            if e<best:best=e;win=p
            if e<1e-6 or e>2*best:break
            pred=pred+.85*(w-z)
        return win,best
    p,e=fit(ws[0]);q,e2=fit(ws[1]);y,wp,_=run(p,x,'depleted');z=run(q,y,'depleted')[0]
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));scale=sqrt(PORT_PHOTONS/bright)
    zn=run(q,y+sampled_noise(nr,y.shape,amp)*scale,'depleted')[0]+sampled_noise(nr,y.shape,amp)*scale
    signal=n*bright*PHOTON_PJ*(1-1/amp)/SOA
    def quote(changed):
        calls=(MVMCall(i,n*n,signal,(PumpRead('weight',i if changed else 0,wp,.99),PumpRead('fixed',0,fixed,1.))) for i in range(17))
        return evaluate(calls,{'weight':ReturnPath(.8+(r-1)*loss[2]),'fixed':ReturnPath(.8+(term_passes-1)*.3)})
    fr=quote(1);re=quote(0)
    short_deficit=1-.99*10**(-(copy_pump_return_db+(r-1)*loss[2])/10)
    extra_copy_refill_fj=1000*wp*(copies-1)*short_deficit/(.25*n*n)
    vis=sum(len(b) for b,_,_ in p)
    return dict(width=n,branches=k,lanes=l,repeated_physical_reads=r,weight_logical_visits=vis,weight_physical_visits=vis*r*copies,
                terminal_physical_visits=2*l*term_passes,compute_guides=k,terminal_guides=1,macs_per_physical_core_transit=n*n/(vis*r*copies),
                active_weight_teeth=n*l,db=db,port_photons=bright,seed=seed,internal_data_idler_pump_loss_db=loss,
                internal_phase_drift_rad=phase,phase_unmodeled=phase_unknown,terminal_target=terminal_eta,terminal_actual=a*a,
                weight_launch_pj=wp,terminal_constant_launch_pj=fixed,basis_error=[e,e2],
                single_expected=np.sqrt((np.sum(abs(y-t)**2)+(amp-1)/bright*y.size)/np.sum(abs(t)**2)),pair_noisy=relative(zn,v),
                pair_det=relative(z,v),fresh_everything_fj=fr['fresh_wall_fj_per_mac']+extra_copy_refill_fj,fresh_W_shared_terminal_fj=fr['wall_fj_per_mac']+extra_copy_refill_fj,
                same17_all_fj=re['wall_fj_per_mac']+extra_copy_refill_fj,coherent_copies=copies,copy_path_db=copy_path_db,short_copy_return_db=copy_pump_return_db,extra_copy_pump_fj=extra_copy_refill_fj,weight_intercall_total_pump_loss_db=.8+(r-1)*loss[2],columns=cols)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--widths',type=int,nargs='+',default=[48,64]);ap.add_argument('--lanes',type=int,nargs='+',default=[2,3])
    ap.add_argument('--db',type=int,nargs='+',default=[24,25]);ap.add_argument('--bright',type=int,default=100000)
    ap.add_argument('--r',type=int,nargs='+',default=[1,2,3,4]);ap.add_argument('--loss',type=float,nargs='+',default=[.05,.15,.3]);a=ap.parse_args()
    for n in a.widths:
        for l in a.lanes:
            for g in a.db:
                for r in a.r:
                    for h in (a.loss if r>1 else [0.]):
                        print(json.dumps(test(n,2,l,g,a.bright,261126,r,[h,h,h]),allow_nan=False),flush=True)
