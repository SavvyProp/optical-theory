"""Resolve depletion of the single FWM pump driving all two-mode phase-sensitive restorers."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.optimize import brentq
from reflectors import OUT,dense,relative
from rectangular_companion import stage
from collective_gain import noise_upper
from balanced_bs import coupling
from subvisits import HNU_DATA

T=10**(-.5/10);R=.99*10**(-.8/10)
PACKET_PJ=60000*2*HNU_DATA*1e-3
def gain(E,S,kappa):
    return (E+S)/(S+E*np.exp(-2*kappa*(E+S)))
def required(S,kappa):
    return brentq(lambda e:gain(e,S,kappa)-1/T,1e-13,100+10*S)

class Restorer:
    def __init__(self,native_norm,nominal_n,policy,stiffness):
        self.n=nominal_n;self.kappa=coupling(25.,1.)[1]/stiffness
        S=PACKET_PJ*T*(native_norm if 'norm' in policy else np.full_like(native_norm,2*nominal_n))
        if policy=='empty':S*=0
        self.goal=np.array([required(s,self.kappa) for s in S]);self.rem=None
        self.cost=0.;self.max_mr=0.;self.max_depleted=0.;self.max_gain_error=0.
    def __call__(self,d,a,e,b,scale):
        target=self.goal;K=self.kappa
        self.cost+=float(np.mean(target if self.rem is None else np.maximum(0.,target-R*self.rem)))
        amp=np.sqrt(T*PACKET_PJ)/scale
        q,h,i,j=[amp*x for x in (d,a,e,b)]
        c0=np.sum(q*j,axis=1)-np.sum(h*i,axis=1)
        s0=np.sum(abs(q)**2+abs(j)**2,axis=1)+np.sum(abs(h)**2+abs(i)**2,axis=1)
        # All optical pairs experience the SAME Bogoliubov map at any z.
        # Moments S,C reduce the coupled ODE exactly even for complex mismatch.
        p=np.sqrt(target).astype(complex);u=np.ones_like(p);v=np.zeros_like(p);S=s0.copy();C=c0.copy()
        def rhs(t):
            u,v,p,S,C=t
            g=K*p*p
            return g*v.conj(),g*u.conj(),-2*K*p.conj()*C,4*np.real(g*C.conj()),g*S
        def adv(t,dx,step):return tuple(x+y*step for x,y in zip(t,dx))
        st=(u,v,p,S,C);dt=.125
        for _ in range(8):
            v1=rhs(st);v2=rhs(adv(st,v1,dt/2));v3=rhs(adv(st,v2,dt/2));v4=rhs(adv(st,v3,dt))
            st=tuple(x+dt*(aa+2*bb+2*cc+dd)/6 for x,aa,bb,cc,dd in zip(st,v1,v2,v3,v4))
        u,v,p,S,C=st
        self.rem=abs(p)**2
        self.max_mr=max(self.max_mr,float(np.max(abs(self.rem+S-target-s0)/(target+s0))),float(np.max(abs(abs(u)**2-abs(v)**2-1))))
        self.max_depleted=max(self.max_depleted,float(np.max(1-self.rem/target)))
        self.max_gain_error=max(self.max_gain_error,float(np.max(abs(T*S/s0-1))))
        u=u[:,None];v=v[:,None];factor=scale/np.sqrt(PACKET_PJ)
        return factor*(u*q+v*j.conj()),factor*(u*h-v*i.conj()),factor*(u*i-v*h.conj()),factor*(u*j+v*q.conj())

def main():
    rows=[]
    for n in (8,16,32,48,64):
        rng=np.random.default_rng(872+n);X=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n));Y=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n))
        # Legal variable amplitudes expose gain compression independent of W.
        X*=np.array([.2,.55,1.,1.])[:,None];Y*=np.array([.2,.55,1.,1.])[:,None]
        ws=dense(n,261126);tar=np.concatenate((X,Y))@ws[0].T@ws[1].T
        for k in (8,16):
            for policy,SF in [('empty',1),('nominal',1),('nominal',4),('norm',1),('norm_noisy',1),('norm_noisy',4)]:
                x=X;y=Y;led=[];rg=np.random.default_rng(641+n)
                for w in ws:
                    eta=.99 if 'norm' in policy else 1.
                    norm=np.sum(abs(x)**2+abs(y)**2,axis=1)
                    measured=norm.copy()
                    if policy=='norm_noisy':
                        # A 1% tap from each input before packing. Use one noisy
                        # scalar shot-count estimate of aggregate launch energy.
                        detected=60000*.01*norm
                        measured=rg.poisson(detected)/(60000*.01)
                    cell=Restorer(measured*eta,n,policy,SF)
                    x,y,r=stage(w,x*np.sqrt(eta),y*np.sqrt(eta),k,.03,.003,9,25.,restoration=cell)
                    x/=np.sqrt(eta);y/=np.sqrt(eta)
                    s=max(1.,float(np.linalg.norm(w,2)))/np.sqrt(eta)
                    # Fixed pump source wall efficiency differs from shaped weight rail.
                    gainpump=cell.cost*1000/(.4*2*n*n)
                    outE=60000*HNU_DATA*np.mean(np.sum(abs(x)**2+abs(y)**2,axis=1))
                    terminal=outE*(1-1/s**2)/(.121*2*n*n)
                    led.append(dict(main_weight_pump=r['core_pump'],active_gain_pump_fj_mac=gainpump,terminal=terminal,
                        partial=r['core_pump']+gainpump+terminal,nominal_gain_pump_pj=cell.goal.tolist(),
                        max_gain_pump_depletion=cell.max_depleted,max_relative_one_visit_gain_error=cell.max_gain_error,
                        ccr_or_photon_invariant_error=cell.max_mr,main_weight_waveform_imprint=r['peak_pump_vector_distortion'],
                        unloaded_noise_proxy=noise_upper(s,n*k,60000,True)))
                out=np.concatenate((x,y));err=relative(out,tar);ratio=np.sqrt(np.sum(abs(out)**2,axis=1)/np.sum(abs(tar)**2,axis=1))
                noise=np.sqrt((led[1]['unloaded_noise_proxy']+np.sum(ws[1]**2)/n*led[0]['unloaded_noise_proxy'])/np.mean(abs(tar)**2))
                rows.append(dict(width=n,subvisits=k,amp_control=policy,stiff_pump_factor=SF,source_teeth=2*n,
                           loaded_pair_error=err,output_to_target_rms_per_column=ratio.tolist(),unloaded_noise_proxy=noise,
                           conditional_rss=np.hypot(err,noise),partial_fj_mac=np.mean([v['partial'] for v in led]),stages=led))
        print(n,flush=True)
    d=dict(sequence=35,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='032/034',
       name="Manley–Rowe loaded two-mode gain pump with one launch-energy setpoint for the entire matrix",
       construction="Restore all computational and reciprocal partner coordinates from one fixed degenerate FWM pump, with opposite squeeze sign for the two complementary pairs. At every microvisit solve du=κp²v*, dv=κp²u*, dp=−2κp*C, dC=κp²S and dS=4Re(κp² C*) for the shared pump, all stimulated pair moments and exact simultaneous Bogoliubov matrix. This includes source-pump depletion and input-dependent gain. For perfectly matched q/b and a/e, target power gain has closed form (S+E)/(S+E exp[−2κ(S+E)]), S the postloss signal+idler total pump-equivalent energy. Its required E is fixed throughout an ideal loss-restored isometry because ||x||²+||y||² is invariant before projection. Optional 1% optical tap measures just one scalar pair energy per MVM and sets the fixed gain pump for every visit; data fields stay optical.",
       hypothesis="An unloaded low-bias PSA can be strongly depleted by N mode pairs; a nominal gain on a typical vector may destroy the amplitude of smaller vectors. One packet-energy measurement could avoid repeated per-stage gain feedback while ensuring near-unity native field for arbitrary input brightness.",
       falsifier="Compare empty-guide bias, fixed unit-RMS calibrated bias, fourfold stiffer pump/weaker guide, exact per-packet norm, and shot-noisy 1% tap. Use four independent input pairs with four amplitudes and two independent W, calculate loaded field, per-column amplitude ratios, exact canonical/Manley–Rowe checks and actual replenishment of the used scalar pump.",
       assumptions="Main SFG centered at twice native carrier and sum-frequency idler three times native; hence the central computational source tone can also drive FWM gain of conjugate pairs. Using .468 telecom CW conversion at 50mW as the gain-coupling anchor in this highly nondegenerate spectral regime, degenerate spectral matching, opposite poling/polarization signs and common broad gain remain unverified. Weight pump .032/pJ at 25% wall, gain pump 40%, .8dB+1% gain-pump return and .5dB physical signal loss, native 60k. Costs replace earlier inline proxy with actual consumed/returned gain-pump electrical power, plus terminal 12.1% amplifier. The tap is charged in launch loss and terminal restoration; detector/driver DC unresolved. External fixed boundary converter remains separately valued in 029/033. Quantum error is expressly an UNLOADED lower proxy; finite pump quantum noise, excess noise and saturation uncertainty preclude qualification.",rows=rows)
    (OUT/'proposal-035.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
