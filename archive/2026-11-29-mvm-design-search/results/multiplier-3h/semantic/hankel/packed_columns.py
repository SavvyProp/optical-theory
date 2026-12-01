"""Use two useful signed-real columns to supply the compensating conjugate pair."""
import json
from datetime import datetime,timezone
import numpy as np
from coherent_bands import OUT,dense,fit,indices,relative
from balanced_pump import rk
from multimode_load import SCALE
from subvisits import cheap_counts,HNU_DATA,HNU_IDLER

def boundary(v,last,p):
    q=v.astype(complex)*SCALE;a=last.astype(complex)*SCALE;p=complex(p)
    def rhs(q,a,p):return -p.conjugate()*a,p*q,-np.vdot(q,a)
    def adv(t,d,dt):return tuple(x+dt*y for x,y in zip(t,d))
    t=(q,a,p);dt=1/40
    for _ in range(40):
        b=rhs(*t);c=rhs(*adv(t,b,dt/2));d=rhs(*adv(t,c,dt/2));e=rhs(*adv(t,d,dt))
        t=tuple(x+dt*(aa+2*bb+2*cc+dd)/6 for x,aa,bb,cc,dd in zip(t,b,c,d,e))
    return -t[0]/SCALE,t[1]/SCALE,t[2]

def main_cell(program,aa,bb,bits=0,mismatch=0.):
    h,s,k=program;n=len(aa);rng=np.random.default_rng(10517+n)
    d=aa[None,:]*SCALE;b=bb[None,:]*SCALE;a=np.zeros_like(d);e=np.zeros_like(b);pump=signal=0.;im=0.
    g=1+mismatch*rng.normal(size=(n,n))
    ph=h/k[:,None]
    if bits:
        st=np.max(abs(ph))/(2**(bits-1)-1);ph=np.rint(ph/st)*st
    for shape,v in zip(ph,k):
        ideal=float(np.vdot(shape,shape).real);p=shape[None,:].astype(complex).copy();pump+=ideal
        steps=max(2,int(np.ceil(14*np.linalg.norm(shape[indices(n)],2))))
        for j in range(v):
            if j:
                power=np.sum(abs(p)**2);pump+=max(0,ideal-power*10**(-.8/10));p*=np.sqrt(ideal/power)
            d,a,e,b,p=rk((d,a,e,b,p),n,g,steps)
            im=max(im,float(np.linalg.norm(p-shape)/np.sqrt(ideal)))
            signal+=float(np.sum((abs(d)**2+abs(e)**2)*HNU_DATA+(abs(a)**2+abs(b)**2)*HNU_IDLER)/SCALE**2*60000*(1-10**(-.5/10))/.121)
    return d[0]/SCALE,b[0]/SCALE,dict(main_pump_fj=pump*1000/(.032*.25),main_gain_fj=signal,pump_imprint=im,visits=int(k.sum()))

def route(pg,xs,ys,sched,*,sharing=2,bits=0,err=0.,hyphase=0.,internal_power=1.,peer_amp=1.):
    n=len(xs.T);K=len(xs);h,s,k=pg;z=np.zeros(n,complex)
    A=(xs+1j*np.exp(1j*hyphase)*ys)/np.sqrt(2)
    V=(xs-1j*np.exp(1j*hyphase)*ys)/np.sqrt(2)
    outx=[];outy=[];core=[];cold_pumps=0.;fresh_ideal=np.pi/2
    dirty=fresh_ideal;calls=0;fpmax=0.;old=None
    def call(v,last):
        nonlocal dirty,calls,cold_pumps,fpmax
        if calls==0 or sched=='cold':cold_pumps+=fresh_ideal**2; p=fresh_ideal
        else:
            # Only .8dB+1% short returns at sustained adjacent pipeline calls.
            # Retain the phase of the surviving fixed-frequency pump.
            cold_pumps+=max(0,fresh_ideal**2-.99*10**(-.8/10)*abs(dirty)**2)
            p=fresh_ideal*np.exp(1j*np.angle(dirty))
        out,extra,dirty=boundary(v,last,p);calls+=1
        fpmax=max(fpmax,abs(dirty-p)/fresh_ideal)
        return out,extra
    def decode(a,b):
        outx.append((a+b)*s/np.sqrt(2*internal_power));outy.append(-1j*(a-b)*s/np.sqrt(2*internal_power))
    for av,vv in zip(A,V):
        if sched=='cold':
            _,bb=call(vv,z);pa,pb,ledger=main_cell(pg,av*np.sqrt(internal_power),bb*np.sqrt(internal_power)*peer_amp,bits,err)
            got,_=call(z,pb);decode(pa,got)
        else:
            got,bb=call(vv,z if old is None else old[1])
            if old is not None:decode(old[0],got)
            pa,pb,ledger=main_cell(pg,av*np.sqrt(internal_power),bb*np.sqrt(internal_power)*peer_amp,bits,err);old=(pa,pb)
        core.append(ledger)
    if sched!='cold':
        got,_=call(z,old[1]);decode(old[0],got)
    xx=np.array(outx);yy=np.array(outy)
    units=sharing*n*n
    # Both usable output fields route through the inverse hybrid. With an
    # unoccupied second input, include ALL physical output light in its ledger.
    total_data=np.mean(np.sum(abs(xx)**2+abs(yy)**2,axis=1))*60000*HNU_DATA
    terminal=total_data*(1-internal_power/s**2)/(.121*units)
    fixed=cold_pumps*1000/(.032*.25*K*units)
    signal=sum(r['main_gain_fj'] for r in core)/(K*units)
    pump=sum(r['main_pump_fj'] for r in core)/(K*units)
    # Two passive hybrids and the separate native spectral reversal routers
    # (0.3 dB x 2), plus estimated 0.5 dB compensated boundary-pass loss each.
    input_energy=np.mean(np.sum(abs(xs)**2+abs(ys)**2,axis=1))*60000*HNU_DATA
    external=(.5*(input_energy+total_data)*(1-10**(-.3/10))*2+(.5*input_energy+.5*total_data/s**2)*(1-10**(-.5/10)))/(.121*units)
    var=(s**2/internal_power*(k.sum()*(10**(.5/10)-1)+2*(10**(.5/10)-1)+2*(10**(.3/10)-1)+1)-1)/60000
    return xx,yy,dict(fixed_boundary_pump_fj_mac=fixed,core_pump_fj_mac=pump,inline_gain_fj_mac=signal,terminal_fj_mac=terminal,
                    outside_routing_gain_fj_mac=external,partial_fj_mac=fixed+pump+signal+terminal+external,
                    main_visits_per_pair=int(k.sum()),actual_boundary_calls_all_columns=calls,nonlinear_guides_low_rate=2,
                    boundary_max_complex_pump_shift=fpmax,main_max_pump_imprint=max(r['pump_imprint'] for r in core),complex_variance=var)

def main():
    rows=[]
    for n in (8,16,24,32):
        rng=np.random.default_rng(875+n);xs=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n));yg=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n))
        ws=dense(n,261126);controls=[]
        for j,w in enumerate(ws):
            h,s,_=fit(w,n,19017+n*97+j,training='unitary',maxiter=450)
            k=cheap_counts(h,n,s,'even',True)
            controls.append((h,s,k))
        for sharing,sub,tag in [(1,.5,'single_cold'),(2,.5,'cold'),(2,.5,'pipeline'),(2,1.,'pipeline_long'),
                              (2,.5,'hybrid_1deg'),(2,.5,'eight_bits'),(2,.5,'joint_mismatch'),(2,.5,'native_quadrature_1pct')]:
            y0=yg if sharing==2 else np.zeros_like(yg);x0=xs.astype(complex)
            if tag=='native_quadrature_1pct':x0+=.01j*rng.normal(size=x0.shape)
            x=x0;y=y0.copy();led=[]
            for h,s,k in controls:
                kv=np.maximum(2,(2*np.rint(k*sub/2)).astype(int))
                x,y,r=route((h,s,kv),x,y,'cold' if 'cold' in tag else 'pipeline',sharing=sharing,
                         bits=8 if tag in ('eight_bits','joint_mismatch') else 0,err=.01 if tag=='joint_mismatch' else 0.,
                         hyphase=np.pi/180 if tag=='hybrid_1deg' else 0.)
                led.append(r)
            xt=x0@ws[0].T@ws[1].T;yt=y0@ws[0].T@ws[1].T
            out=np.concatenate((x,y)) if sharing==2 else x;tar=np.concatenate((xt,yt)) if sharing==2 else xt
            err=relative(out,tar);var=led[1]['complex_variance']+np.sum(ws[1]**2)/n*led[0]['complex_variance']
            noise=np.sqrt(var/np.mean(abs(tar)**2))
            rows.append(dict(width=n,actual_independent_columns=4*sharing,columns_per_main_evaluation=sharing,scenario=tag,
                             source_pump_teeth=2*n-1,systematic_pair=err,complex_noise=noise,rss_pair=np.hypot(err,noise),
                             conditional_mean_fj_mac=np.mean([r['partial_fj_mac'] for r in led]),stages=led))
        print(n,flush=True)
    result=dict(sequence=27,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='020/021/023',
        name="Two useful signed-real columns supply both the conjugate pump-compensation partner and a native second output",
        construction="A lossless 90° optical two-port hybrid maps two separate real native packets x,y to u=(x+i y)/sqrt(2) and v=(x−i y)/sqrt(2)=u*. A passive tooth-order reversal and single fixed-tone frequency converter launch v in the reciprocal idler pair; u launches in the data pair. The balanced arbitrary real-W Hankel cell emits Wu on its A data band and Wv on its B idler band. Convert Wv back, route the two fields through the inverse hybrid, and emit separate signed native Wx and Wy. All values are propagated optically; no projection, homodyne, or phase conjugator. A single-column tail uses vacuum on the y port and still restores its original encoding. A reciprocal boundary SFG swap can upconvert the next pair's v while downconverting the previous completed pair's Wv in the SAME physical traversal, including fill and drain. A shared core need not have the same W as its boundary neighbor; within each pair W must be common.",
        hypothesis="Each optical companion can carry real work for independent MVM columns, so balancing the actual pump need not sacrifice a column or require active optical conjugation. Restoring both native outputs also avoids discarding their complementary 3 dB branch.",
        falsifier="Full finite fixed-pump boundary waveguide including both simultaneously occupied bands and returned scalar pump phase, plus full finite-pump two-mode-pair computational guide. Evaluate four independent x/y packet pairs through two independently programmed dense matrices. Test cold fills, adjacent pipeline, single-column vacuum tail, hybrid phase, pump bit depth, 1% peer mismatch, and residual unwanted input quadrature.",
        assumptions="Fixed boundary converter and core assumed same .032/pJ, 25% wall and 0.8dB return; dedicated synchronization needed for two opposite boundary directions. Fresh source pays each independent main-mask cold fill even across equal W columns. Boundary streaming gets short-loop fixed-tone credit only with sustained adjacent throughput; otherwise use cold, where each pair costs two separate full fixed pulses. Both-color inline 0.5dB loss at 12.1% with ASE proxy, two external 0.3dB hybrid/reversal loss budgets and compensated 0.5dB boundary each direction. Distinct two-pair mode matching, spectral reversal channels, delays/polarization, controls and gain data unpriced. Does not apply to two arbitrary complex W columns and does not assume the second useful signed column is always available.",rows=rows)
    (OUT/'proposal-027.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
