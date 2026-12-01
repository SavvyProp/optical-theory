"""DFG bright-superposition converter returns all packed idlers to native grid."""
import argparse,json
from math import sqrt,pi
import numpy as np
from scipy.optimize import least_squares
from packed_lanes import work,solve
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,SOA,sampled_noise
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def converter(lanes,eta,kind):
    b=2*lanes;target=np.full(b,sqrt(eta/b))
    if kind=='selective':
        q=np.full(b,np.arcsin(sqrt(eta))/sqrt(b))
        return q,target
    def kernel(q):
        # P(theta) along an unbounded coarse frequency lattice, num normalized
        # so the interacting input amplitude in theta is sum_j q_j exp(ij theta).
        z=2048
        p=np.fft.ifft(q,n=z)*z
        t=p*np.sinc(abs(p)/pi)
        return (np.fft.fft(t)/z)[:b].real
    def obj(q):
        return np.concatenate((kernel(q)-target,1e-6*q))
    best=None
    for launch in [.45,1.,1.8,3.,4.]:
        v=least_squares(obj,launch*target,max_nfev=100,gtol=1e-10,xtol=1e-10,ftol=1e-10)
        if best is None or np.linalg.norm(v.fun)<np.linalg.norm(best.fun):best=v
    return best.x,kernel(best.x)

def run(n,k,l,gamp_db,eta,kind,ret_loss,terminal_slope=4.,seed=261126,outer=11,design=None,port_photons=PORT_PHOTONS):
    u,c=converter(l,eta,kind) if design is None else design
    a=sum(c)/sqrt(2*l);achieved=a*a
    relative_weights=c*sqrt(2*l)/a
    gamp=10**(gamp_db/10);geff=gamp*achieved;ng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    ws=ng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=ng.uniform(-sqrt(3),sqrt(3),(16,n));t=x@ws[0].T;z=t@ws[1].T
    up=max(16,l*4);slope=4.;optedge=1.5
    ps=[solve(w,k,l,slope,geff,0.,optedge,up,outer,guard=1.,taploss=.3,terminal_weights=relative_weights)[0] for w in ws]
    def mul(p,x):
        return work(p,x,slope,geff,up,0.,optedge,'depleted',guard=1.,taploss=.3,terminal_weights=relative_weights,port_photons=port_photons)
    y,pump,_=mul(ps[0],x);zz=mul(ps[1],y)[0];nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]))
    noise_scale=sqrt(PORT_PHOTONS/port_photons)
    noisy=mul(ps[1],y+sampled_noise(nr,y.shape,gamp)*noise_scale)[0]+sampled_noise(nr,y.shape,gamp)*noise_scale
    fixed=np.sum(u**2)/(.008*terminal_slope)
    signal=n*port_photons*PHOTON_PJ*(1-1/gamp)/SOA
    # W varies, local DFG pump retains its oscillator reference across W;
    # repeated and changed matrix policies are priced separately.
    def quote(change):
        reader=(MVMCall(i,n*n,signal,(PumpRead('W',i if change else 0,pump,.99),
                                      PumpRead('terminal',0,fixed,1.))) for i in range(17))
        return evaluate(reader,{'W':ReturnPath(.8),'terminal':ReturnPath(ret_loss)})
    fresh=quote(True);both=quote(False)
    return dict(width=n,port_photons=port_photons,compute_guides=k,terminal_nonlinear_guides=1,lanes=l,gamp_db=gamp_db,matching_compute_gain_db=10*np.log10(geff),
                target_transfer=eta,actual_combined_transfer=achieved,kind=kind,relative_per_band_coefficients=relative_weights.tolist(),
                ang_area_sq=sum(u*u),terminal_slope=terminal_slope,terminal_pump_optical_pj=fixed,weight_pump_optical_pj=pump,signal_amp_wall_pj=signal,
                terminal_path_loss_db=ret_loss,weight_path_loss_db=.8,fresh_everything_fj=fresh['fresh_wall_fj_per_mac'],
                fresh_W_shared_terminal_fj=fresh['wall_fj_per_mac'],same17_both_fj=both['wall_fj_per_mac'],
                single_expected=np.sqrt((np.sum(abs(y-t)**2)+(gamp-1)/port_photons*y.size)/np.sum(abs(t)**2)),
                pair_noisy=relative(noisy,z),pair_deterministic=relative(zz,z),seed=seed,columns=len(x),
                weight_teeth=l*n,terminal_teeth=2*l,terminal_pump_span_thz=(2*l-1)*n*.025)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--widths',nargs='+',type=int,default=[48,64]);a.add_argument('--branches',type=int,default=2)
    a.add_argument('--lanes',nargs='+',type=int,default=[3]);a.add_argument('--gains',nargs='+',type=float,default=[24,26]);a.add_argument('--etas',nargs='+',type=float,default=[.2,.4,.65,.85,.97])
    a.add_argument('--types',nargs='+',default=['selective','unrestricted']);a.add_argument('--loss',type=float,default=.8);a.add_argument('--slope',type=float,default=4.)
    z=a.parse_args()
    for n in z.widths:
        for l in z.lanes:
            for typ in z.types:
                for eta in z.etas:
                    conv=converter(l,eta,typ)
                    for g in z.gains:
                        print(json.dumps(run(n,z.branches,l,g,eta,typ,z.loss,terminal_slope=z.slope,design=conv),allow_nan=False),flush=True)
