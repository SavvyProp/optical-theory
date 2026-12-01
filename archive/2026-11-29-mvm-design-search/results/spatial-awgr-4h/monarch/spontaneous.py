"""Normally ordered DFG spontaneous noise in the flat, undepleted matched-guide limit.

The doubled vacuum covariance includes the two correlated outputs of the fixed
parametric head, all programmable DFG interactions, independent vacuum injected
by passive losses, and exact finite linear emission filters. Passive vacuum and
the previously charged SOA ASE are distinct; only excess photons above vacuum
are reported. Paired-head replays already include one input-vacuum contribution,
so the total diagnostic is not blindly added to their reported variance. This linearized audit omits
depletion-induced changes to the Jacobian, pump quantum noise, and material walk.
"""
import datetime,json
import numpy as np
from tile_packet import HERE,make_w
from independent_holdouts import specs


class Vacuum:
    def __init__(self,F,modes):
        self.n=modes;self.F=F;self.z=np.broadcast_to(np.eye(2*modes,dtype=complex)[None]/2,(F,2*modes,2*modes)).copy()
    def opa(self,A,B,h):
        n=self.n;mu=np.cosh(abs(h));nu=np.exp(1j*np.angle(h))*np.sinh(abs(h));idx=np.r_[A,B,A+n,B+n];other=np.r_[B+n,A+n,B,A]
        c=np.concatenate([mu,mu,mu,mu],axis=1);v=np.concatenate([nu,nu,nu.conj(),nu.conj()],axis=1)
        z=self.z.copy();self.z[:,idx,:]=c[:,:,None]*z[:,idx,:]+v[:,:,None]*z[:,other,:]
        z=self.z.copy();self.z[:,:,idx]=c[:,None,:]*z[:,:,idx]+v.conj()[:,None,:]*z[:,:,other]
    def passive(self,idx,amplitude):
        n=self.n;ix=np.r_[idx,idx+n];amp=amplitude
        self.z[:,ix,:]*=amp;self.z[:,:,ix]*=amp;self.z[:,ix,ix]+=.5*(1.-amp**2)
    def roll(self,idx):
        n=self.n;P=np.arange(2*n);P[idx]=np.roll(idx,1);P[idx+n]=np.roll(idx+n,1);self.z=self.z[:,P,:][:,:,P]
    def photons(self,idx):return np.maximum(0,self.z[:,idx,idx].real-.5)

def run(label,base,cl,geo,wide,seed=65198391):
    c={**base,'device_seed':559741,'joint_epochs':0,'loaded_epochs':0};m=c['m'];n=m*c['k']*(2 if wide else 1);F=c['samples'];w=make_w(np.random.default_rng(seed),n,'dense');o=cl(c,w,c['device_seed']);S=np.arange(m);I=S+(2 if wide else 1)*m
    Q=Vacuum(F,(3 if wide else 2)*m);T=S+m;G=10**((o.c['gain']+o.c['trim']+(0 if wide else c.get('deployment_trim_db',0.)))/10)
    if wide:
        # Independent vacuum at both native input modes. Unitary inlet AWGR does not
        # color vacuum. Uniform flat head couples a signal mode with its vacuum image.
        Q.opa(S,T,np.full((F,m),np.arcsinh(c['image_conversion']),complex));Q.passive(S,10**(-(c['image_guide_db']+c.get('time_mux_db',0.))/20))
        Q.passive(T,10**(-(c['image_guide_db']+c.get('image_selector_db',0.)+c.get('time_mux_db',0.))/20))
    for t,mask in enumerate(o.pumps):
        b=t%2 if wide else 0;current=T if b else S;Q.opa(current,I,np.asarray(mask).T)
        if wide:
            if t//2+1<m:Q.passive(current,10**(-c.get('lap_db',.15)/20))
            if t+1<len(o.pumps):Q.passive(I,10**(-c.get('idler_lap_db',.10)/20))
            Q.roll(current)
        else:
            if t+1<len(o.pumps):Q.passive(S,o.guidepass);Q.passive(I,o.guidepass)
            Q.roll(S)
    Q.passive(I,o.port);nn=Q.photons(I)
    # Response to time-basis impulses; the output index is the second dimension.
    K=o.causal_op(np.eye(F,dtype=complex));weight=(abs(K)**2).sum(axis=1)
    signal_spont=float((nn*weight[:,None]).sum());after=signal_spont*G;wanted=c['brightness']*n
    return dict(case=label,N=n,seed=seed,nominal_unsaturated_gain=G,extra_DFG_photons_before_SOA_after_both_filter_shapes=signal_spont,
        extra_DFG_photons_per_emitted_native_packet_with_nominal_gain=after,extra_DFG_full_field_RMS_relative=np.sqrt(after/wanted),
        max_generated_photons_per_time_bin=float(nn.max()),mean_generated_photons_per_time_bin=float(nn.mean()),trace_of_two_filter_chain=float(weight.sum()),
        nominal_signal_photons=wanted,assumptions='Undepleted, independent effective q,t couplings and flat, zero-walk cells. Wigner covariance with all return losses injecting independent vacuum; subtract 1/2 before normal-ordering.')

def main():
    a=Vacuum(2,2);kap=.7;a.opa(np.array([0]),np.array([1]),np.full((2,1),kap,complex));err=float(np.max(abs(a.photons([1])-np.sinh(kap)**2)));assert err<1e-12
    a.passive(np.array([0,1]),.8);assert abs(a.photons([1])[0,0]-.8**2*np.sinh(kap)**2)<1e-12
    pts={z[0]:z for z in specs()};row=[]
    for lab in ['A64-matched','A64-noise','time128-resident','time128-packed','time128-fresh']:
        row.append(run(*pts[lab]));(HERE/'DFG-quantum-covariance.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),single_squeezer_test_abs_error=err,results=row),indent=1))
if __name__=='__main__':main()
