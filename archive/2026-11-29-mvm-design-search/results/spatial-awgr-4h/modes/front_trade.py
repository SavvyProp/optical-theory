"""Frontend waveform error/pump tradeoff used to steer the next coupled-area replays."""
from dataclasses import asdict,replace
import json,math,sys
import numpy as np
from weak import HERE,HPJ
from ring import propagate
from quadrature import Front

def response(k,B,g,tap,relative,eta,round_db=1.08,ns=3072):
    # A long complex Gaussian optical envelope models time samples of a
    # random signed pair of comb quadratures. Complex powers remain matched.
    rng=np.random.default_rng(821901);z=(rng.normal(size=ns)+1j*rng.normal(size=ns))*math.sqrt(k)
    norm=math.sqrt(2*.032*relative*HPJ*B);a=np.ascontiguousarray(z*norm*math.sqrt(tap));i=np.zeros_like(a);p=np.full_like(a,g,dtype=complex)
    propagate(ns,a,i,p,8);bypass=math.sqrt(1-tap)*10**(-.045/20)
    linear=math.sqrt(tap)*math.cosh(g);mix=(linear**2/(bypass**2+linear**2) if eta<0 else eta)
    outS=math.sqrt(mix)*a/norm+math.sqrt(1-mix)*bypass*z;outI=i/norm
    zbar=z.conj();gs=np.vdot(z,outS)/np.vdot(z,z);gi=np.vdot(zbar,outI)/np.vdot(z,z)
    residual=.5*(np.linalg.norm(outS/gs-z)**2+np.linalg.norm(outI/gi-zbar)**2)/np.linalg.norm(z)**2
    dep=1-float(np.mean(abs(p)**2))/g**2;ratio=float(abs(p.mean()))/g;R=96;rt=10**(-round_db/20);u=min(.95,rt*ratio)
    high=2*g*g/(.25*.032*relative*10**(-.35/10))*(1/R+(1-1/R)*(1-u*rt*ratio)**2)/(1-u*u)
    return dict(gain_signal=float(gs.real),gain_conjugate=float(gi.real),front_distortion=math.sqrt(residual),front_depletion=dep,front_pj_2rails=high,coupler=u)

def ranked(B=90000):
    base=response(64,B,.79,1.,1.,-1);s=1/base['gain_signal']**2+1/base['gain_conjugate']**2;choices=[]
    for tau in (.22,.35,.50,.70,1.):
        for g in (.65,.8,1.,1.16,1.33):
            for slope in (.25,.45,.70,1.):
                for eta in ((-1.,.25) if tau<1 else (-1.,)):
                    r=response(64,B,g,tau,slope,eta);pool=154.7*(1/r['gain_signal']**2+1/r['gain_conjugate']**2)/s
                    r.update(photons=B,front=tau,g=g,slope=slope,mix=eta,approx_bank_pj=pool,approx_total_pump_pj=pool+r['front_pj_2rails']);choices.append(r)
    return choices

def main():
    rows=[]
    for B in (60000,90000,120000,180000):
        pool=ranked(B)
        for limit in (.015,.025,.035,.045,.055,.075,.10):
            allowed=[r for r in pool if r['front_distortion']<limit];
            if allowed:rows.append(dict(limit=limit,**min(allowed,key=lambda z:z['approx_total_pump_pj'])))
    (HERE/'front-distortion-energy.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':main()
