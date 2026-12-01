"""Sharp sampled peak bounds for a known real matrix and bounded input set."""
import json
from pathlib import Path
import numpy as np
from physics import D,F,N,RAILS,T,compiler,config,weight,RingBank

def certificate(w,bank=None,peak_w_limit=8.,seed=185273):
    bank=bank or RingBank()
    c=config();m=c.oversample*F
    p,dec,_=compiler(bank,m,c.terminal_pad)
    B=np.asarray(w).reshape(RAILS,D,N)
    if bank.rail_delay_bins:
        H,_=dec
        mats=np.einsum('rs,smn->rmn',H.T,
                  np.einsum('rfd,rdi->rfi',p,np.einsum('sr,rdn->sdn',H,B)))
    else:mats=np.einsum('fd,rdn->rfn',p,B)
    t=np.arange(m)
    A=(np.fft.ifft(mats,n=m,axis=1)*m*np.exp(-2j*np.pi*(F-1)/2*t[None,:,None]/m))
    residual=float(abs(A.imag).max())
    A=A.real.reshape(-1,N)
    # Here x_i=1 represents brightness photons, and each row of A is the
    # precompiled desired output electric field on one guide/sample.
    watts=c.brightness*(6.62607015e-34*299792458/1540e-9)/(T*1.e-12)
    ball2=np.linalg.norm(A,axis=1)
    box=np.sum(abs(A),axis=1)
    rr=np.random.default_rng(seed)
    random_peak=np.max((A@rr.choice([-1.,1.],(N,64)))**2,axis=0)*watts
    return dict(seed=seed,grid=m,imaginary_residual=residual,input_box_max_abs_coordinate=1,
        exact_sampled_peak_w_box=float(np.max(box)**2*watts),input_ball_radius=np.sqrt(N),
        exact_sampled_peak_w_l2_ball=float(N*np.max(ball2)**2*watts),
        peak_w_limit=peak_w_limit,sufficient_uniform_box_scale=float(np.sqrt(peak_w_limit/watts)/max(box)),
        sufficient_uniform_ball_scale=float(np.sqrt(peak_w_limit/watts/N)/max(ball2)),
        random_sign_input_peak_w_quantiles=np.quantile(random_peak,[0,.5,.95,1]).tolist())

if __name__=='__main__':
    records=[]
    for seed in [862537,617381]:
        W=weight(seed,0,None)
        for b in [RingBank(),RingBank(rail_delay_bins=(1,2,4))]:
            records.append(dict(matrix_seed=seed,delay_bins=b.rail_delay_bins,**certificate(W,b,seed=seed)))
    p=Path(__file__).resolve().parent/'bounds.json';p.write_text(json.dumps(records,indent=1)+'\n')
