"""Optional chip-model predistortion of fixed optical pump masks.

A full-rank orthogonal set of dense, real calibration inputs measures the
complex coefficient matrix of the actual finite optical time evolution at the
declared brightness, prior to ASE. The test vectors, weight pair, pump return
noise and second-stage optical fields are independent of those regressions.
Run-time electrical or optical data conversion is unnecessary. A real chip whose
as-built model cannot predict these fields would need per-weight calibration.
"""
import numpy as np
from walk_program import compile_walk
from banked_star import HPJ

def predistort(op,w):
    c=op.c;n=op.n;target=np.asarray(w,dtype=complex)*10**(c.get('model_target_db',.10)/20);program=np.array(w,dtype=complex)
    rng=np.random.default_rng(c.get('model_seed',431));batch=c.get('model_batch',4)
    count=c.get('model_probes',n);count=max(4,min(n,count))
    op.nonlinear_fit=[];norm=max(1e-14,np.linalg.norm(w))
    rho=.35**(c['issue_ps']/1200)
    loggain=min(c['gain_db']+c['trim_db'],c['cap_db'])*np.log(10)/10
    avg_energy=np.sum(abs(w.reshape(op.h,op.f,n))**2,axis=(1,2))*op.bright*HPJ
    initial=loggain-rho/(1-rho)*avg_energy*(1-1/op.gain)/c['sat_pj']
    for it in range(c['model_fit']):
        q,_=np.linalg.qr(rng.normal(size=(n,count)));x=q.T*np.sqrt(n)
        y=np.zeros((count,n),complex);out_energy=0.
        for start in range(0,count,batch):
            xx=x[start:start+batch];pulse=op.encode(xx);raw,_,_=op.flow(pulse,None,None,rng,True)
            _,clean,_,_,_,_=op.amplifier(raw,np.broadcast_to(initial,(len(xx),op.h)),rng)
            y[start:start+len(xx)]=op.decode(clean)
            out_energy+=np.sum(abs(clean-op.encode(xx@target.T))**2)/op.FS
        coeff=(x@target.T-y).T@x/n
        ratio=np.linalg.norm(coeff)/norm
        alpha=min(c.get('model_step',.75),c.get('model_step_clip',.30)/max(ratio,1e-15))
        op.nonlinear_fit.append(dict(iteration=it,probes=count,full_clean_field_rms=float(np.sqrt(out_energy)/max(1e-15,np.linalg.norm(x@target.T))),
            complex_native_coefficient_correction=float(ratio),step=float(alpha)))
        program+=alpha*coeff
        op.make_program(op,program)
