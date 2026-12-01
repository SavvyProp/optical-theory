"""Lossy unitary IQ twin rails with original separate physical comb ports at every boundary."""
import json
from math import sqrt
import numpy as np
from integrated_native import Stage
from cascade_gain import calibration_gain
from inverse_program import relative
def run(seed,split_db,hold_ns,dbcm,sl,cols=17,streams=3):
    n=48;k=2;l=2;tm=4;db=25;br=100000;ga=10**(db/10)
    g=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=g.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    xs=g.uniform(-sqrt(3),sqrt(3),(cols,streams,n));nr=np.random.default_rng(seed+578);train=np.random.default_rng(seed+827);st=[];amps=[]
    # Equalize the paired rails to the longer arm to retain an orthogonal
    # transform for arbitrary signed inputs; the physical longer arm is explicit.
    drop=split_db+hold_ns*1000*.0299792458/2.2*dbcm;u=10**(-drop/20)
    def iq(shape):return (train.uniform(-sqrt(3),sqrt(3),shape)+1j*train.uniform(-sqrt(3),sqrt(3),shape))/sqrt(2)
    for i,w in enumerate(ws):
        s=Stage(w,k,l,tm,db,br,sl,.65,.03,40.,.03,streams,seed+32*i)
        cm=s.train(iq((24,n))*u);vv=iq((5,streams,n));pre=np.array([s.before(z*u) for z in vv]);ref=(vv@w.T)/u
        b,_,make=calibration_gain(n,ga,br,10.,28.,.35,3.01,pre,ref,.03);a=make(b+.12)
        s.reset();s.current.mean=cm;st.append(s);amps.append(a)
    err=tot=0.;gain=[[],[]];am=[0.,0.]
    for i in range(0,cols,2):
        xs0=xs[i:min(cols,i+2)];present=len(xs0);z=xs0.astype(complex)
        for j,(s,a) in enumerate(zip(st,amps)):
            before=z;target=before@ws[j].T
            if present==2:encoded=np.stack(((z[0]+1j*z[1])*u/sqrt(2),(z[0]-1j*z[1])*u/sqrt(2)))
            else:encoded=z*u
            clean=[];res=[]
            for p in encoded:
                pr=s.before(p);c,r,e,*_=a.step(pr,nr);clean.append(c);res.append(r);am[j]+=e
            def decode(v):
                if len(v)==1:return np.array(v)*u
                return np.stack(((v[0]+v[1])*u/sqrt(2),-1j*(v[0]-v[1])*u/sqrt(2)))
            out=decode(clean);z=decode(res);gain[j].extend((20*np.log10(abs(np.sum(out*target.conj(),axis=-1)/np.sum(abs(target)**2,axis=-1)))).ravel().tolist())
        target=xs0@ws[0].T@ws[1].T;err+=np.sum(abs(z-target)**2);tot+=np.sum(abs(target)**2)
    prices=[(s.paid/.25+s.term.charge/.25+e)*1000/(cols*n*n) for s,e in zip(st,am)]
    return dict(n=n,k=k,l=l,tm=tm,db=db,brightness=br,slope=sl,seed=seed,source_teeth=190,span_thz=5.95,
                input_output_scheme='Two physically independent native signed combs, optical balanced encoder and decoder at both matrix boundaries',
                balanced_split_excess_loss_db=split_db,delay_hold_ns=hold_ns,delay_loss_db_cm=dbcm,one_encoder_or_decoder_path_loss_db=drop,
                calls=cols,physical_packets=cols,compute_visits_per_optical_packet=24,DFG_visits_per_packet=8,nonlinear_guides_per_stage=3,
                all_complex_physical_output_pair_RMS=sqrt(err/tot),stage_energy_fj_per_real_MAC=prices,
                real_native_projected_gain_db_quantiles=[np.quantile(v,[0,.05,.5,1]).tolist() for v in gain],both_quadratures_retained=True)
if __name__=='__main__':
    for seed in [101,159]:
        for slope in [4.,1.]:
            for loss,ns in [(0.,0.),(.1,.1),(.1,1.)]:
                print(json.dumps(run(seed,loss,ns,.03,slope),allow_nan=False),flush=True)
