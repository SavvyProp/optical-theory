"""Fit one device transfer on calibration matrices, then freeze it for unseen W.

The correction acts only on already-programmed pump waveforms. It accepts no
per-matrix optical probes in deployment. Final masks are projected back to the
physically available tooth addresses. The device-specific calibration lifetime
and deployment source preparation remain separate accounting scenarios.
"""
import argparse,json,time
import numpy as np
from tile_packet import HERE,make_w,replay
from loaded_fit import LoadedTaper
from tapered_fit import TaperedFit
from taper_holdout import BASE


def filename(c,dev):
    return HERE/f"common-pump-transfer-B{c['brightness']:g}-G{c['gain']:g}-D{dev}.npz"


def fit(c,device,ntrain):
    A=[];Y=[];rng=np.random.default_rng(91835013+device);secs=[]
    for j in range(ntrain):
        w=make_w(rng,c['m']*c['k'],'dense');t=time.monotonic()
        model=LoadedTaper({**c,'record_initial':True},w,device)
        A.append(model.initial_pumps);Y.append(np.asarray(model.pumps));secs.append(time.monotonic()-t)
    A=np.asarray(A);Y=np.asarray(Y);spec=np.fft.fft(A,axis=-1);delta=Y-A
    p=abs(A)**2;mean=p.mean(axis=0)
    cubic=A*(p-mean)/(mean+np.mean(mean)*.2)
    a=np.zeros_like(A[0]);b=np.zeros_like(a);d=np.zeros_like(a)
    for _ in range(5):
        rem=delta-np.fft.ifft(spec*b,axis=-1)
        e00=(abs(A)**2).sum(axis=0);e11=(abs(cubic)**2).sum(axis=0)
        e01=(A.conj()*cubic).sum(axis=0)
        reg=.08*np.mean(e00)+.05*e00;e00+=reg;e11+=reg*2
        det=np.maximum(1e-18,e00*e11-abs(e01)**2)
        r0=(A.conj()*rem).sum(axis=0);r1=(cubic.conj()*rem).sum(axis=0)
        a=(e11*r0-e01*r1)/det;d=(e00*r1-e01.conj()*r0)/det
        rem=np.fft.fft(delta-A*a-cubic*d,axis=-1)
        n=(abs(spec)**2).sum(axis=0)
        b=(spec.conj()*rem).sum(axis=0)/(n+.08*np.mean(n)+.05*n)
    pred=A*a+cubic*d+np.fft.ifft(spec*b,axis=-1)
    report=dict(dt_s=secs,train_relative_residual=float(np.linalg.norm(pred-delta)/np.linalg.norm(delta)),
                correction_vs_initial=float(np.linalg.norm(delta)/np.linalg.norm(A)),
                calibration_vectors=ntrain*c['m']*c['k'],device=device)
    np.savez_compressed(filename(c,device),a=a,b=b,d=d,mean=mean,report=json.dumps(report))
    return report


class CommonTaper(TaperedFit):
    def __init__(self,c,w,device):
        super().__init__(c,w,device);data=np.load(filename(c,device));fs=self.fs
        A=np.asarray(self.pumps);spec=np.fft.fft(A,axis=-1)
        p=abs(A)**2;mean=data['mean'];cubic=A*(p-mean)/(mean+np.mean(mean)*.2)
        change=A*data['a']+cubic*data['d']+np.fft.ifft(spec*data['b'],axis=-1)
        extra=c.get('cg_extra_bins',4);valid=np.arange(-extra,self.fmax+self.k+extra)%fs
        ds=np.fft.fft(change,axis=-1); proj=np.zeros_like(ds);proj[:,:,valid]=ds[:,:,valid]
        self.pumps=list(A+c.get('transfer_step',1.)*np.fft.ifft(proj,axis=-1))


def main():
    panel=[{**BASE,'brightness':br,'gain':g} for br,g in [(180000.,28.5),(240000.,27.5)]]
    reports=[]
    for c in panel:
        for device in [701,702]:
            if not filename(c,device).exists():reports.append(fit(c,device,12))
    (HERE/'common-calibration-training.json').write_text(json.dumps(reports,indent=1))
    fn=HERE/'common-calibration-holdouts.jsonl';done=set()
    if fn.exists():
        for line in fn.open():
            v=json.loads(line);done.add((v['case'],v['seed']))
    with fn.open('a',buffering=1) as out:
        for seed in [12053717,50198734,71425349,62051710]:
            for c in panel:
                for nf in [1.,1.6,2.3]:
                    for style in ['weak finite compiler','device trained once']:
                        cfg={**c,'nsp':nf};label=f"B{c['brightness']} nsp{nf} {style}"
                        if (label,seed) in done:continue
                        cls=TaperedFit if style.startswith('weak') else CommonTaper
                        r=replay(cfg,seed,96,2,factory=cls)
                        out.write(json.dumps(dict(case=label,seed=seed,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
