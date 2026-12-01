"""Physical external-API check with x and i*x, each having an independently cold pump."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from complex_mvm import complex_normal
from guide_search import HERE,save


def check():
    rng=np.random.default_rng(110673);n=512
    a=complex_normal(rng,(n,n))/np.sqrt(n);x=complex_normal(rng,n)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);np.save(folder/'A.npy',a);np.save(folder/'x.npy',np.array([x,1j*x]))
        d=dict(rows=128,signal_reuse=4,input_replay='butterfly',front_db=7,output_db=35,reuse=1,
               roll=.12,end_cal='temporal',mask_trim_db=1.7)
        subprocess.run([sys.executable,'-B',str(HERE/'system_run.py'),'--input',str(folder/'x.npy'),'--matrix',
                        str(folder/'A.npy'),'--out',str(folder/'receipt.json'),'--fields',str(folder/'field.npz'),
                        '--design',json.dumps(d),'--simulation',json.dumps(dict(noise=False,nodes=14,workers=3))],check=True)
        data=np.load(folder/'field.npz');y=data['coordinates'];z=data['waveforms']
        def error(actual,target):return float(np.linalg.norm(actual-target)/np.linalg.norm(target))
        result=dict(size=n,seed=110673,design=d,external_comb_shape=list(data['native_combs'].shape),
                    waveform_same_quadrature_rotation_error=error(z[1],1j*z[0]),
                    coordinate_same_quadrature_rotation_error=error(y[1],1j*y[0]),
                    coordinate_conjugate_rotation_error=error(y[1],-1j*y[0]),
                    dense_reference_rms=error(y[0],a@x))
        save(HERE/'physical-quadratures.json',result)
        print(result)


if __name__=='__main__':check()
