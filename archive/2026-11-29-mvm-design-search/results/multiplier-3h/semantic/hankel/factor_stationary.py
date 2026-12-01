"""Keep one actual shaped pulse per factor while exchanging independent stored data columns."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,program,relative
from rectangular_companion import evolve
from multimode_load import SCALE
from subvisits import HNU_DATA,HNU_IDLER

def optical_energy(d,a,e,b):
    return 60000*(np.sum(abs(d)**2)*HNU_DATA+np.sum(abs(a)**2)*HNU_IDLER+
                  np.sum(abs(e)**2)*HNU_DATA+np.sum(abs(b)**2)*HNU_IDLER)/SCALE**2

def stage(w,x,y,k,*,shared,mismatch,storage_db,store_phase,reverse):
    n=len(w);K=len(x);pre,sgn,vec,s,m=program(w,'dilation');assert not pre
    d=np.pad((x+1j*y)/np.sqrt(2)*SCALE,((0,0),(0,n)))*sgn
    b=np.pad((x-1j*y)/np.sqrt(2)*SCALE,((0,0),(0,n)))*sgn
    vec=np.asarray(vec);step=np.max(abs(vec))/(2**8-1);vec=np.rint(vec/step)*step
    tone=np.arange(m)[None,:]+np.arange(-1,2)[:,None]
    ma=np.where((tone>=0)&(tone<m),np.array([.03,1.,.03])[:,None],0.)
    mb=ma*(1+mismatch*np.random.default_rng(n+772).normal(size=ma.shape));tone=tone.clip(0,m-1)
    rng=np.random.default_rng(7612+n);pump=signal=memory=0.;maxim=0.;worst=1.
    order=list(reversed(range(K))) if reverse else list(range(K))
    for factor,v in enumerate(vec):
        shape=v*np.pi/k;nominal=np.vdot(shape,shape).real;p=shape[None,:].astype(complex).copy()
        for z,item in enumerate(order):
            aa=np.zeros((1,3),complex);ee=np.zeros_like(aa);dd=d[item:item+1];bb=b[item:item+1]
            for j in range(k):
                if j==0 and (z==0 or not shared):
                    p=shape[None,:].astype(complex).copy();pump+=nominal
                else:
                    rem=np.sum(abs(p)**2);pump+=max(0,nominal-rem*10**(-.8/10));p*=np.sqrt(nominal/rem)
                dd,aa,ee,bb,p=evolve((dd,aa,ee,bb,p),tone,ma,mb,max(3,int(np.ceil(40/k))))
                signal+=optical_energy(dd,aa,ee,bb)*(1-10**(-.5/10))/.121
            maxim=max(maxim,float(np.linalg.norm(p-shape)/np.sqrt(nominal)))
            worst=min(worst,float(abs(np.vdot(p[0],shape))**2/(np.vdot(p[0],p[0]).real*nominal)))
            d[item]=dd[0];b[item]=bb[0]
        if shared and K>1 and factor+1<len(vec):
            # Route each packed data pair through the waiting store after each
            # completed reflector only, when both single idlers are nearly empty.
            E=60000*np.sum(abs(d)**2*HNU_DATA+abs(b)**2*HNU_IDLER)/SCALE**2
            memory+=E*(1-10**(-storage_db/10))/.121
            # A differential color phase is measurable at the final decoder.
            b*=np.exp(1j*store_phase*rng.normal(size=(K,1)))
    dd=d[:,:n]*s/SCALE;bb=b[:,:n]*s/SCALE
    xx=(dd+bb)/np.sqrt(2);yy=-1j*(dd-bb)/np.sqrt(2)
    den=2*n*n*K
    term=60000*HNU_DATA*np.sum(abs(xx)**2+abs(yy)**2)*(1-1/s**2)/(.121*den)
    var=(s*s*(n*k*(10**(.5/10)-1)+(n-1)*(10**(storage_db/10)-1)*(shared and K>1)+1)-1)/60000
    return xx,yy,dict(main_pump=pump*1000/(.032*.25*den),inline=signal/den,store_gain=memory/den,terminal=term,
          partial=(pump*1000/(.032*.25)+signal+memory)/den+term,worst_returned_pump_fidelity=worst,max_shape_distortion=maxim,noise_var=var)

def main():
    rows=[]
    for n in (16,32,48,64):
        ws=dense(n,261126);rg=np.random.default_rng(646+n)
        X=rg.uniform(-np.sqrt(3),np.sqrt(3),(8,n));Y=rg.uniform(-np.sqrt(3),np.sqrt(3),(8,n))
        # Chronologically first fields load the nonlinear process most heavily.
        X[0]=np.sqrt(3)*np.sign(ws[0][0]);Y[0]=np.sqrt(3)*np.ones(n)
        for K in (1,2,4,8):
            xp=X[:K];yp=Y[:K];tar=np.concatenate((xp,yp))@ws[0].T@ws[1].T
            baseline=None
            for scheme,shared,reverse,db,phi in [('fresh_each_pair',False,False,0.,0.),('same_pulse',True,False,.2,0.),
                    ('same_reverse',True,True,.2,0.),('same_1dB_random_phase',True,False,1.,.01)]:
                x=xp;y=yp;led=[];k=8
                for w in ws:
                    x,y,r=stage(w,x,y,k,shared=shared,mismatch=.003,storage_db=db,store_phase=phi,reverse=reverse);led.append(r)
                out=np.concatenate((x,y))
                if baseline is None:baseline=out.copy()
                det=relative(out,tar);noise=np.sqrt((led[1]['noise_var']+np.sum(ws[1]**2)/n*led[0]['noise_var'])/np.mean(abs(tar)**2))
                wait=(K-1)*k*.32 if shared else 0.
                rows.append(dict(width=n,packed_pairs=K,actual_matrix_columns=2*K,scheme=scheme,source_teeth=2*n,
                         main_guide_visits_for_whole_WX=K*n*k,physical_pump_memories=1,
                         stored_two_color_vector_pairs=K if shared else 1,worst_wait_per_completed_factor_ns=wait,
                         illustrative_fiber_path_m_at_ng_1p5=wait*1e-9*299792458/1.5,
                         order_or_reuse_effect=relative(out,baseline),loaded_pair=det,noise=noise,rss_pair=np.hypot(det,noise),
                         mean_partial_fj_mac=np.mean([r['partial'] for r in led]),stages=led))
        print(n,flush=True)
    d=dict(sequence=36,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='010/032/033',
      name="Factor-stationary full W×X on one physical shaped pump, with cross-column memory and data holding loss",
      construction="Instead of N dedicated pump waveform stores, load one new QR reflector mask, circulate its SAME physical 2N-tooth pulse across k identical microvisits for each of K independent packed input pairs in order, then switch to the next factor. Between factors, store each of the K two-color data vectors; scalar bright-state idlers reset at factor boundaries. This computes 2K useful columns of the same dense W. New unrelated W always incurs one cold fill per changed factor. A single pair is a separate cold comparison.",
      hypothesis="A stable matrix over columns permits genuine residual pump reuse without a bank of N stored weight masks. It costs K buffered optical vectors and can introduce chronological crosstalk if the preceding vector imprints the pump.",
      falsifier="Keep the actual complex pump after every prior input, restore only its total returned power, compare fresh resets, forward versus reverse input order and a bright adversarial first column. Send the resulting data into an independently supplied second W. Vary waiting loss and phase, log pump shape and output difference caused by reuse itself.",
      assumptions="0.32ns single-pulse round trip, no hidden per-tooth pulse copies or sub-round-trip pump reuse. Waiting for other vectors takes (K−1)k laps per reflector; K packed two-color delay slots and same-wavelength routing are physical requirements. Conditional short and lossy stores incur 0.2 or 1dB complete insertion per factor plus 0/0.01rad RMS differential color phase, independent of length; path length is given explicitly for hardware verification. 9-bit weights, 3% satellite rows, 0.3% reciprocal error, .8dB pump return, 0.5dB computational pass, 12.1% gain and 60k photons/unit. Actual eight pairs are an experiment, not guaranteed data statistics. Native boundary converter/hybrids separately examined in 029/033, not included in these partial core figures. No cross-matrix pulse reuse is credited.",rows=rows)
    (OUT/'proposal-036.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
