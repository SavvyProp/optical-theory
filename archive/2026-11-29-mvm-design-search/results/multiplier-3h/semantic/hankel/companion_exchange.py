"""Exchange physical lane assignments of a reciprocal pair on successive visits."""
import json
from datetime import datetime,timezone
import numpy as np
from coherent_bands import OUT,dense,fit,relative,indices
from balanced_pump import rk
from multimode_load import SCALE
from subvisits import cheap_counts,HNU_DATA,HNU_IDLER

def profile(n,err,kind):
    rg=np.random.default_rng(1921+n)
    if kind=='tap':m=rg.normal(size=2*n-1)[indices(n)]
    elif kind=='symmetric':
        z=rg.normal(size=(n,n));m=(z+z.T)/np.sqrt(2)
    else:m=rg.normal(size=(n,n))
    return 1+err*m

def stage(h,s,k,x,f,err,kind,scheme,calibrate=True):
    n=len(x.T)
    G=profile(n,err,kind);I=np.ones_like(G)
    pairs=[(I,G)] if scheme=='static' else [(I,G),(G,I)]
    if scheme=='exchange_transpose':pairs.extend([(I,G.T),(G.T,I)])
    # Only programmable per-tap correction; no per-edge control is granted.
    average=np.mean([ma for ma,mb in pairs],axis=0)
    sums=np.bincount(indices(n).ravel(),average.ravel())/np.bincount(indices(n).ravel())
    d=x.astype(complex)*SCALE*np.sqrt(f);a=np.zeros_like(d);e=np.zeros_like(d);b=d.conj()
    im=0.;pump=0.;signal=0.;count=0;extra=.0 if scheme=='static' else .12 if scheme=='exchange' else .35
    for h0,v in zip(h,k):
        shape=(h0/sums if calibrate else h0)/v;ideal=np.vdot(shape,shape).real
        p=np.broadcast_to(shape,(len(x),len(shape))).astype(complex).copy()
        pump+=ideal
        steps=max(2,int(np.ceil(14*np.linalg.norm(shape[indices(n)],2))))
        for j in range(v):
            if j:
                power=np.sum(abs(p)**2,axis=1);pump+=np.mean(np.maximum(ideal-power*10**(-.8/10),0.));p*=np.sqrt(ideal/power)[:,None]
            d,a,e,b,p=rk((d,a,e,b,p),n,pairs[count%len(pairs)],steps)
            count+=1
            im=max(im,float(np.max(np.linalg.norm(p-shape,axis=1)/np.sqrt(ideal))))
            power=np.mean(np.sum((abs(d)**2+abs(e)**2)*HNU_DATA+(abs(a)**2+abs(b)**2)*HNU_IDLER,axis=1))
            signal+=power/SCALE**2*60000*(1-10**(-(.5+extra)/10))/.121/n**2
    y=s*d/(SCALE*np.sqrt(f));gain=s*s/f
    terminal=60000*HNU_DATA*np.mean(np.sum(abs(y)**2,axis=1))*(1-1/gain)/(.121*n*n)
    return y,dict(visits=count,pump_imprint=im,pump_fj_mac=pump*1000/(.032*.25*n*n),signal=signal,terminal=terminal,
        complex_noise_var=(gain*(count*(10**((.5+extra)/10)-1)+1)-1)/60000)

def run():
    rows=[]
    for n in (8,16,24,32):
        rng=np.random.default_rng(82661+n)
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(5,n))*np.exp(1j*rng.uniform(-np.pi,np.pi,(5,n)))
        mats=dense(n,261126);target=x@mats[0].T@mats[1].T;programs=[]
        for j,w in enumerate(mats):
            h,s,_=fit(w,n,19017+n*97+j,training='unitary',maxiter=450)
            programs.append((h,s,cheap_counts(h,n,s,'even',True)))
        for kind in ('tap','symmetric','raw'):
            for scheme in ('static','exchange','exchange_transpose'):
                for err,sub in ((.01,.5),(.01,1.),(.03,1.)):
                    y=x;reports=[]
                    for h,s,k0 in programs:
                        k=np.maximum(4,(4*np.rint(k0*sub/4)).astype(int))
                        y,r=stage(h,s,k,y,.5,err,kind,scheme);reports.append(r)
                    res=relative(y,target);sigma=reports[1]['complex_noise_var']+np.sum(mats[1]**2)/n*reports[0]['complex_noise_var']
                    nr=np.sqrt(sigma/np.mean(abs(target)**2))
                    rows.append(dict(width=n,profile=kind,scheme=scheme,mismatch=err,subdivision_ratio=sub,pump_teeth=2*n-1,
                        systematic_pair=res,complex_noise=nr,rss_pair=np.hypot(res,nr),partial_core_fj_mac=np.mean([r['pump_fj_mac']+r['signal']+r['terminal'] for r in reports]),
                        stages=reports))
        print(n,flush=True)
    result=dict(sequence=26,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='020/021/023',
       name="Exchange physical mode assignments to average static mismatch in the compensated Hankel multiplier",
       construction="Route computational and conjugated companion fields between the two simultaneously phase-matched physical mode pairs A/B on alternating microvisits. The average left/right guide response becomes the same. A more demanding four-visit control additionally exchanges the two calibrated spectral mode labels, realizing transposed pair response on visits 3–4. Its averaged coupling is symmetric, as required by the compensation identity. A known scalar per anti-diagonal removes only the available mean coupling error. No independent matrix-entry correction is assumed.",
       hypothesis="Fixed mismatch in two nominally reciprocal guides or polarizations is partly removable by exchanging assignments in time. Raw nonsymmetric overlap errors will retain a leading residual after simple exchange, while symmetric or tap-dependent errors average away.",
       falsifier="Compare fixed lanes, two-state exchange and four-state transposition under 1% or 3% static variation structured per pump tooth, symmetric by mode pair, or fully asymmetric. Full finite pump evolution includes scalar-power top-ups. Charge an assumed extra 0.12 dB per exchange cycle or 0.35 dB with transposition for error/noise tradeoffs.",
       assumptions="A bipolar physical transfer that realizes transpose at fixed logical color order is an additional unverified routable primitive. A simple assignment exchange needs dual-band 2×2 polarization/spatial switching; skew, phase and bias unpriced. 25% pump wall,.032/pJ 0.8dB return, 60k photons/unit, .5dB base loss, quantum-limited 12.1% signal gain; core excludes required conjugate input mapper and amplifier noise feedback through pumps. Fresh arbitrary W pair.",rows=rows)
    (OUT/'proposal-026.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run()
