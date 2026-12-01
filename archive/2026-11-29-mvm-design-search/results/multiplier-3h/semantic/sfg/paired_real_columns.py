"""Pack two independent real columns into I and Q for a real-valued arbitrary matrix."""
import json,math
from math import sqrt
import numpy as np
from integrated_native import Stage
from cascade_gain import calibration_gain
from inverse_program import relative

def test(n,k,l,tm,db,br,sl,seed,columns,paired,clock,return_db,margin,streams=3):
    rg=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rg.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    inputs=rg.uniform(-sqrt(3),sqrt(3),(columns,streams,n));count=2 if paired else 1;packets=math.ceil(columns/count)
    trng=np.random.default_rng(seed+734);nr=np.random.default_rng(seed+339);st=[];amps=[];g0=10**(db/10)
    def seed_input(shape):
        r=trng.uniform(-sqrt(3),sqrt(3),shape)
        return (r+1j*trng.uniform(-sqrt(3),sqrt(3),shape))/sqrt(2) if paired else r
    for m,w in enumerate(ws):
        a=Stage(w,k,l,tm,db,br,sl,.65,.03,40.,.03,streams,seed+m);cm=a.train(seed_input((24,n)))
        v=seed_input((5,streams,n));pre=np.array([a.before(z) for z in v]);target=v@w.T
        bias,_,make=calibration_gain(n,g0,br,10.,db+3,.35**clock,3.01,pre,target,.03)
        amp=make(bias+margin);a.reset();a.current.mean=cm;a.current.r=10**(-return_db/20);a.term.ret=10**(-return_db/20)
        st.append(a);amps.append(amp)
    err=ref=0.;perr=[];gain=[[],[]];ampcost=[0.,0.];quadrature=[]
    for p in range(packets):
        ix=p*count;tw=paired and ix+1<columns
        z=(inputs[ix]+1j*inputs[ix+1])/sqrt(2) if tw else inputs[ix].astype(complex)
        # The last odd physical packet contains a single full-brightness real column.
        t=z@ws[0].T@ws[1].T
        for j,(a,am,w) in enumerate(zip(st,amps,ws)):
            local=z@w.T;before=a.before(z);clean,z,e,*_=am.step(before,nr);ampcost[j]+=e
            if tw:
                for measured,wanted in [(clean.real,local.real),(clean.imag,local.imag)]:
                    gain[j].extend((20*np.log10(abs(np.sum(measured*wanted,axis=1)/np.sum(wanted*wanted,axis=1)))).tolist())
            else:gain[j].extend((20*np.log10(abs(np.sum(clean.real*local.real,axis=1)/np.sum(local.real**2,axis=1)))).tolist())
        pairs=[(z.real*sqrt(2),t.real*sqrt(2)),(z.imag*sqrt(2),t.imag*sqrt(2))] if tw else [(z.real,t.real)]
        for y,v in pairs:err+=np.sum((y-v)**2);ref+=np.sum(v*v);perr.append(relative(y,v))
        quadrature.append(relative(z,t))
    f=1000/(columns*n*n);rails=[]
    for j,a in enumerate(st):rails.append(dict(W=a.paid/.25*f,terminal=a.term.charge/.25*f,signal_amp=ampcost[j]*f,total=(a.paid/.25+a.term.charge/.25+ampcost[j])*f))
    return dict(n=n,k=k,l=l,tm=tm,db=db,photons_per_physical_tooth=br,slope=sl,seed=seed,real_W_columns=columns,paired_real_IQ=paired,
                physical_optical_packets=packets,physical_packet_spacing_ns=clock,conditional_complete_pump_return_db=return_db,mean_useful_real_columns_per_packet=columns/packets,
                actual_real_fj_each=rails,real_column_energy_weighted_RMS=sqrt(err/ref),physical_complex_packet_mean_RMS=np.mean(quadrature),
                real_column_error_range=[min(perr),max(perr)],per_stage_projected_gain_quantiles_real=[np.quantile(g,[0,.05,.5,1]).tolist() for g in gain],
                source_teeth=l*(2*n-1),span_thz=((3*l-1)*n-2)*.025,installed_guides=k+1,compute_visits_per_packet=n//l,
                mean_real_MACs_per_compute_visit=columns*n*n/(packets*(n//l)),terminal_visits_per_packet=l*tm,margin_db=margin,
                interface='One paired complex optical packet enters and leaves in the identical encoded format. Independent real comb output ports require a separately costed optical unpacker. Distinct matrices or two arbitrary complex input columns cannot share these two real quadratures.')
if __name__=='__main__':
    for n,k,l,tm,db,br in [(48,2,2,4,25,100000),(72,6,1,2,27,150000)]:
        for seed in [101,159]:
            for sl in [4.,1.]:
                for cols,pack,clock,loss in [(17,False,1,.8),(17,True,1,.8),(17,True,2,.8),(17,True,2,1.6),(2,True,1,.8),(34,True,1,.8)]:
                    print(json.dumps(test(n,k,l,tm,db,br,sl,seed,cols,pack,clock,loss,.1),allow_nan=False),flush=True)
