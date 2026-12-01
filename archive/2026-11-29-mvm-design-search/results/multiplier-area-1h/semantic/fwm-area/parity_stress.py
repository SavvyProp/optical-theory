"""Resolve the impact of physical mode isolation, unequal nonlinear overlap and phase mismatch."""
from dataclasses import replace
import json
import numpy as np
from area import HERE,selector_stride
from tagged_dfg import Setting,tt,ff,select_difference,normalized
from parity_dfg import trial
from packed import append


def basis(n,leak):
    nt=4*selector_stride(n);rg=np.random.default_rng(7351+n)
    s=Setting(width=n,selector_db_per_level=0.,samples_per_tooth=4);phase=np.zeros(int(np.log2(selector_stride(n))))
    x=np.zeros((2*n,nt),complex);x[:n,:n]=np.eye(n);x[n:,:n]=1j*np.eye(n);y=x;tar=x[:,:n];frac=[]
    for _ in range(2):
        w=normalized(rg.normal(size=(n,n))+1j*rg.normal(size=(n,n)));raw=np.zeros_like(x);odd=np.zeros_like(x)
        for i in range(0,n,2):
            ps=np.zeros((2,nt),complex);ps[:,:n]=w[i:i+2].conj();pt=tt(ps)
            b=pt[:,None,:]*tt(y).conj();selected=np.stack([select_difference(np.stack((v,v),axis=1),s,rg,False,phase) for v in b])
            a=np.zeros((2,nt));a[0,i]=a[1,i+1]=1;a=tt(a)
            raw+=ff(a[0]*selected[0].conj()+a[1]*selected[1].conj());odd+=ff(a[1]*selected[0].conj()+a[0]*selected[1].conj())
        frac.append(float(np.sum(abs(odd)**2)/(np.sum(abs(odd)**2)+np.sum(abs(raw)**2))))
        y=np.sqrt(1-leak)*raw+np.sqrt(leak)*odd;tar=tar@w.T
    return dict(width=n,port_power_leakage=leak,whole_complex_two_stage_rel=float(np.linalg.norm(y[:,:n]-tar)/np.linalg.norm(tar)),odd_dump_fraction=frac)


if __name__=='__main__':
    (HERE/'parity-basis.json').write_text(json.dumps([basis(n,l) for n in (32,48,64,128) for l in (0,.0001,.005,.02)],indent=2)+'\n')
    dest=HERE/'parity-stress.jsonl'; starts=[json.loads(l) for l in (HERE/'parity-validation.jsonl').read_text().splitlines()];best=[]
    for n in (32,64):
        samples=[r for r in starts if r['config']['width']==n and r['config']['group']==1]
        if samples:best.append(min(samples,key=lambda r:r['full_packet_noisy_rms']+.1*max(0,-r['gain'])))
    for row in best:
        d={k:v for k,v in row['config'].items() if k in Setting.__dataclass_fields__};s=Setting(**d)
        for er,phase in ((0.,0.),(.01,.03),(.05,.15),(.10,.4),(.20,1.)):
            append(dest,trial(s,.0001,er,phase))
