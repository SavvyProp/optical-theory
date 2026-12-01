"""Anti-symmetric high-pump exchange to refocus common-parasitic SHG."""
import json,argparse
from type0_loaded import HERE,NativePair,np,PHOTON,SOA,norms

def panel(cfg,run=3):
    d=NativePair(**cfg);rng=np.random.default_rng(70022)
    tr=rng.uniform(-np.sqrt(3),np.sqrt(3),(3,64));_,mu,_=d.flow(tr,train=True)
    out=[]
    for which in ('dense','aligned','aligned_row'):
        X=rng.uniform(-np.sqrt(3),np.sqrt(3),(3,64))
        if which=='aligned':X[:]=1
        if which=='aligned_row':X[:]=np.sign(d.w[0])
        st=None;ee=0.;ey=0.;en=0.;nn=0.;g=[];pw0=0.;pw=0.;dip=[];common=[]
        for j in range(run):
            if which=='dense':X=rng.uniform(-np.sqrt(3),np.sqrt(3),X.shape)
            y,st,meta=d.flow(X,mu,st,cold=j==0);t=X@d.w.T
            ey+=norms(t);ee+=norms(y-t);en+=norms(y);nn+=len(X)
            if j==0:pw0=meta['pump_source_this_pj']
            else:pw=meta['pump_source_this_pj']
            dip.append(meta['pump_depleted_fraction']);common.append(meta['common_pump_dump_fraction'])
            g.extend(20*np.log10(np.maximum(1e-15,abs(np.sum(y*t.conj(),axis=1))/np.maximum(1e-30,np.sum(abs(t)**2,axis=1)))))
        pump=(pw0+(d.reads-1)*pw)/d.reads
        amp=en/nn*d.br*PHOTON*(1-1/d.g)/SOA
        ase=64*(d.g-1)/d.br
        out.append(dict(panel=which,expected_rms=float(np.sqrt((ee+ase*nn)/max(ey,1e-20))),
            absolute_error_per_coordinate=float(np.sqrt((ee+ase*nn)/(nn*64))),
            core_fj=(pump+amp)*1000/4096,pump_fj=pump*1000/4096,
            min_projected_db=float(min(g)),median_projected_db=float(np.median(g)),
            mean_fractional_pump_drop=float(np.mean(dip)),mean_common_pump_fraction=float(np.mean(common))))
    return dict(config=cfg,rows=out)

def suite(name):
    if name=='physics':
        for profile in ('flat','fit-0','qpm12'):
            for kind in ('dense','identity','aligned','null'):
                for k in (0,1,3,7):
                    yield dict(pitch=25.,profile=profile,kind=kind,echo_count=k,ns=256,mult=2,
                        hops=.15,port_db=1.4,phase_error=.002)
    else:
        for p in (25.,40.,50.):
            for ll in (13.,21.):
                for profile in ('fit-0','qpm12'):
                    for count,loss in ((0,0.),(1,.05),(3,.05),(3,.15)):
                        yield dict(pitch=p,profile=profile,kind='dense',length_mm=ll,echo_count=count,
                            echo_low_db=loss,echo_high_db=loss*2,ns=256,mult=3,hops=.15,
                            native_db_cm=.25,high_db_cm=.9,retained=.7,port_db=1.4,phase_error=.002)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=('physics','loss'));o=a.parse_args()
    with (HERE/('type0-echo-'+o.mode+'.jsonl')).open('w') as dst:
        for r in suite(o.mode):
            dst.write(json.dumps(panel(r))+'\n');dst.flush()
