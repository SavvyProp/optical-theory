"""Finite-saturation native comb amplifier and causal 17-column gain recovery."""
import argparse,json
from math import exp,log,sqrt
import numpy as np
from serial_terminal import design
from packed_lanes import solve,work
from inverse_program import PHOTON_PJ,PORT_PHOTONS,SOA,relative
from grouped_circular_stress import to_time
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

class Amplifier:
    def __init__(self,n,gain,bright,sat,cap_db,rho,nf,margin,streams):
        self.n=n;self.g=gain;self.pb=bright;self.sat=sat;self.rho=rho
        e=n*bright*PHOTON_PJ*margin
        pre=np.expm1(e/sat)/np.expm1(e/gain/sat)
        self.req=np.log(pre)+rho/(1-rho)*(e-e/gain)/sat
        self.available=min(self.req,cap_db*np.log(10)/10)
        self.state=np.full(streams,min(np.log(pre),self.available));self.nsp=max(1.,10**(nf/10)/2)
    def step(self,y,rng,ase=True):
        n=self.n;ns=8*n;f=to_time(y,ns)
        en=abs(f)**2*self.pb*PHOTON_PJ/ns
        cumulative=np.cumsum(en,axis=1);vin=np.pad(cumulative[:,:-1],((0,0),(1,0)))
        gprev=np.exp(self.state[:,None])
        out=np.log1p(gprev*np.expm1(cumulative/self.sat))*self.sat
        vout=np.pad(out[:,:-1],((0,0),(1,0)))
        delta=out-vout
        instantaneous=np.divide(delta,en,out=np.broadcast_to(gprev,en.shape).copy(),where=en>1e-20)
        instantaneous=np.maximum(instantaneous,1.)
        unit=f*np.sqrt(instantaneous)
        clean=np.fft.fft(unit,axis=1)[:,:n]/ns
        noise=0.
        if ase:
            v=(rng.normal(size=f.shape)+1j*rng.normal(size=f.shape))/sqrt(2)
            noise=np.fft.fft(v*np.sqrt(ns*self.nsp*(instantaneous-1)/self.pb),axis=1)[:,:n]/ns
        emitted=out[:,-1];incident=cumulative[:,-1]
        post=self.state-(emitted-incident)/self.sat
        self.state=self.available+(post-self.available)*self.rho
        return clean,clean+noise,np.mean(emitted-incident)/SOA,10*np.log10(gprev[:,0]),float(1-np.sum(abs(clean)**2)/(np.sum(abs(unit)**2)/ns))
def test(n,k,l,gdb,bright,seed,sat,cap,rho,nf,margin,calls=17,streams=5):
    m=3;u,c=design(l,.55,m,.25,.08,.25,.3)
    alpha=np.sum(c)/sqrt(2*l);rw=c*sqrt(2*l)/alpha
    g=10**(gdb/10);eff=g*alpha**2;up=max(16,4*l)
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(calls,streams,n));nr=np.random.default_rng(seed+731)
    progs=[solve(w,k,l,4.,eff,0.,1.5,up,12,guard=1.,taploss=.3,terminal_weights=rw)[0] for w in ws]
    amps=[Amplifier(n,g,bright,sat,cap,rho,nf,margin,streams) for j in range(2)]
    def field(j,f):
        y,p,_=work(progs[j],f,4.,eff,up,0.,1.5,'depleted',guard=1.,taploss=.3,terminal_weights=rw,port_photons=bright)
        return y/sqrt(g),p
    opt=[];errors=[[],[]];ener=[];load=[];scales=[];leak=[];expected=[];absr=[]
    for col in x:
        target=col@ws[0].T;target2=target@ws[1].T
        pre,p=field(0,col);opt.append(p)
        y,yn,cost,loaded,loss=amps[0].step(pre,nr)
        pre2,_=field(1,yn);zz,zn,_,_,_=amps[1].step(pre2,nr)
        errors[0].append(relative(yn,target));errors[1].append(relative(zn,target2))
        absr.append(np.mean(abs(zn-target2)**2))
        expected.append(np.mean(abs(target2)**2));ener.append(cost);load.append(loaded.tolist());leak.append(loss)
        scales.extend((20*np.log10(abs(np.sum(y*target.conj(),axis=1)/np.sum(abs(target)**2,axis=1)))).tolist())
    e=np.mean(ener);fixed=sum(u*u)/.032
    def quote(changed):
        cs=(MVMCall(i,n*n,ener[i],(PumpRead('W',i if changed else 0,opt[i],.99),PumpRead('term',0,fixed,1.))) for i in range(calls))
        return evaluate(cs,{'W':ReturnPath(.8),'term':ReturnPath(.8+.3*(m-1))})
    fr=quote(True);rep=quote(False)
    return dict(width=n,gain_db=gdb,port_photons=bright,seed=seed,saturation_energy_pj=sat,available_small_signal_cap_db=cap,
                recovery_persistence=rho,noise_figure_db=nf,nominal_fullscale_factor=margin,required_small_signal_gain_db=10*np.log10(np.exp(amps[0].req)),
                first_pulse_gain_db=load[0][0],min_loaded_gain_db=np.min(load),max_loaded_gain_db=np.max(load),
                native_projection_scale_db_quantiles=np.quantile(scales,[0,.05,.5,.95,1]).tolist(),mean_out_of_band_power=np.mean(leak),
                mean_single_noisy=np.mean(errors[0]),mean_pair_noisy=np.mean(errors[1]),energy_weighted_pair_rms=sqrt(np.mean(absr)/np.mean(expected)),
                max_batch_pair_error=max(errors[1]),mean_signal_amplifier_wall_pj=e,
                fresh_W_shared_terminal_fj=fr['wall_fj_per_mac'],same17_both_fj=rep['wall_fj_per_mac'],
                serial_conversion_visits=2*l*m,actual_terminal_eta=alpha**2,calls=calls,independent_streams=streams)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=48);p.add_argument('--gain',type=float,default=25);p.add_argument('--bright',type=int,default=100000)
    p.add_argument('--sat',nargs='+',type=float,default=[.3,1.,3.,10.]);p.add_argument('--cap',nargs='+',type=float,default=[24.,27.,30.])
    p.add_argument('--rho',nargs='+',type=float,default=[.01,.35]);p.add_argument('--nf',nargs='+',type=float,default=[3.01,5.]);z=p.parse_args()
    for s in z.sat:
        for c in z.cap:
            for r in z.rho:
                for f in z.nf:
                    print(json.dumps(test(z.width,2,2,z.gain,z.bright,261126,s,c,r,f,1.),allow_nan=False),flush=True)
