"""Large true matrices under finite tooth count/span using an explicitly paid slower native pitch."""
import argparse,json,math
from math import pi,sqrt
import numpy as np
from ordinary_diagonals import layout,flow
from serial_terminal import design
from rate_schedule import rate
from inverse_program import PORT_PHOTONS,PHOTON_PJ,SOA,sampled_noise,relative
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def test(n,k,l,seed,gdb,bright,slope_25,pitch,epochs,block=12,probes=10):
    g0=10**(gdb/10);u,co=design(l,.65,3,.25,.08,.25,.3,groups=l);alpha=co.sum()/sqrt(l);rw=co*sqrt(l)/alpha;g=g0*alpha**2
    slope=slope_25*pitch/25;fixed=np.sum(u*u)/(.008*slope);up=max(8,4*l+4)
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(probes,n));t=x@ws[0].T;v=t@ws[1].T
    signs=np.random.default_rng(855+n);ix=np.arange(n);dct=np.sqrt(2)*np.cos(pi*np.outer(ix,ix+.5)/n);dct[0]/=sqrt(2)
    def fit(w):
        b=w.astype(complex).copy();hist=[];ref=signs.choice([-1.,1.],size=(min(12,n),n));tar=ref@w.T;best=np.inf;win=b.copy()
        for j in range(epochs+1):
            p=layout(b,k,l,g,slope);check=flow(p,ref,g,slope,rw,bright,'rotation',up=up,pitch_ghz=pitch)[0]
            e=relative(check,tar);hist.append(e)
            if e<best:best=e;win=b.copy()
            if j==epochs or e>2*best:break
            frame=dct[signs.permutation(n)][:,signs.permutation(n)]*signs.choice([-1.,1.],size=n)
            # Each normalized frame spans every direction without a giant
            # n-by-n-by-oversampling memory allocation at every step.
            for start in range(0,n,block):
                u=frame[start:start+block]
                a=flow(layout(b,k,l,g,slope),u,g,slope,rw,bright,'rotation',up=up,pitch_ghz=pitch)[0]
                b+=.85*((u@w.T-a).T@u)/n
        return layout(win,k,l,g,slope),hist
    p,h=fit(ws[0]);q,h2=fit(ws[1])
    z=flow(p,x,g,slope,rw,bright,'depleted',up=up+8,pitch_ghz=pitch)
    y,wp,kept=z;z=flow(q,y,g,slope,rw,bright,'depleted',up=up+8,pitch_ghz=pitch)[0]
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));s=sqrt(PORT_PHOTONS/bright)
    zn=flow(q,y+sampled_noise(nr,y.shape,g0)*s,g,slope,rw,bright,'depleted',up=up+8,pitch_ghz=pitch)[0]+sampled_noise(nr,y.shape,g0)*s
    signal=n*bright*PHOTON_PJ*(1-1/g0)/SOA;vis=sum(len(x) for x,_ in p);depth=max(len(x) for x,_ in p);period=1000/pitch
    width=period*(1+(depth-1)/n);slot=max(320.,width+160)
    rr=rate(n,k,vis,3*l,wp,fixed,signal,width,.8,1.4,visit_ps=slot)
    def cost(ch):
        events=(MVMCall(i,n*n,signal,(PumpRead('W',i if ch else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17))
        return evaluate(events,{'W':ReturnPath(.8),'end':ReturnPath(1.4)})
    fr=cost(1);re=cost(0);sr=rr['installed_with_separate_reservoirs']
    return dict(width=n,k=k,lanes=l,db=gdb,brightness=bright,seed=seed,source_25ghz_slope=slope_25,used_effective_pj_slope=.008*slope,
                native_pitch_ghz=pitch,native_packet_ps=period,internal_guarded_packet_ps=width,visit_time_ps=slot,
                weight_teeth=l*(2*n-1),source_span_thz=((3*l-1)*n-2)*pitch/1000,raw_idler_span_thz=(3*l*n-3)*pitch/1000,
                sketch_epochs=epochs,block=block,train_subset_errors=[h,h2],heldout_columns=probes,retained_output_fractions=kept,
                single_expected=np.sqrt((np.sum(abs(y-t)**2)+(g0-1)/bright*y.size)/np.sum(abs(t)**2)),pair_noisy=relative(zn,v),pair_det=relative(z,v),
                weight_pump_pj=wp,terminal_pump_pj=fixed,area_only_fresh_W_fj=fr['wall_fj_per_mac'],area_only_same17_fj=re['wall_fj_per_mac'],
                one_ghz_installed=sr['total_guides'],one_ghz_fresh_W_fj=sr['tuned_long_return']['freshW_shared_terminal'],
                one_ghz_same17_fj=sr['tuned_long_return']['same17'],compute_visits=vis,
                active_fiber_length_and_dispersion_unverified=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--pairs',nargs='+',default=['96x5','128x8','192x12','256x16']);a.add_argument('--epochs',type=int,default=2)
    a.add_argument('--slope',type=float,nargs='+',default=[4.,1.]);a.add_argument('--seed',type=int,default=261126);z=a.parse_args()
    for pair in z.pairs:
        n,k=map(int,pair.split('x'));pitch=min(25.,6500/(2*n-2))
        for s in z.slope:
            print(json.dumps(test(n,k,1,z.seed,25,100000,s,pitch,z.epochs,block=12),allow_nan=False),flush=True)
