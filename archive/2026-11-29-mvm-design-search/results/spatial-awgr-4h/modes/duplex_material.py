"""Joint QPM for two independently supplied pump modes and a common even idler."""
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path
import json,math,sys
import numpy as np
from weak import HERE
sys.path.insert(0,str(HERE.parent/'intermodal'))
from guide import mode,shape,ng,EPS0,C,L_LOW,L_HIGH
from scipy.stats import qmc

@lru_cache(maxsize=60)
def geom(w,h,e):
    low=[mode(L_LOW,w,h,e,j) for j in range(9)];high=[mode(L_HIGH,w,h,e,j) for j in range(18)]
    if low[2] is None or low[-1] or high[-1]:return
    n=sum(x is not None for x in low);m=sum(x is not None for x in high)
    if n>6:return
    x=np.linspace(-9.,9.,420);y=np.linspace(-4.,4.,210);xm=abs(x)<=w/2;ym=abs(y)<=h/2
    lo=[shape(x,u[0],j%2) for j,u in enumerate(low[:n])];hi=[shape(x,u[0],j%2) for j,u in enumerate(high[:m])]
    vy=np.trapezoid(shape(y,low[0][1],False)**2*shape(y,high[0][1],False)*ym,y)
    fac=math.sqrt(2*(2*np.pi*C/(L_HIGH*1e-6))**2/(EPS0*C**3))*25e-12*1e6*.01*vy
    nL=np.array([u[0][0] for u in low[:n]]);nH=np.array([u[0][0] for u in high[:m]])
    try:gL=np.array([ng(L_LOW,w,h,e,j) for j in range(n)]);gH=np.array([ng(L_HIGH,w,h,e,j) for j in range(m)])
    except ValueError:return
    ov=np.zeros((m,n,n));dk=np.zeros_like(ov)
    for i,j in combinations_with_replacement(range(n),2):
        for b in range((i+j)%2,m,2):
            z=fac*np.trapezoid(lo[i]*lo[j]*hi[b]*xm,x)/math.sqrt(nL[i]*nL[j]*nH[b]);
            ov[b,i,j]=ov[b,j,i]=z;dk[b,i,j]=dk[b,j,i]=2*np.pi*1000*(nH[b]/L_HIGH-(nL[i]+nL[j])/L_LOW)
    return dict(geometry=(w,h,e),ov=ov,dk=dk,gL=gL,gH=gH,n=n,m=m)

def possibilities(g,k,pitch):
    n=g['n'];m=g['m'];ov=g['ov'];dk=g['dk'];lo=g['gL'];hi=g['gH'];width=(k-1)*pitch/1000
    rows=[]
    for target,sa in [(0,2),(2,0)]:
        for sb in range(1,min(4,n),2):
            for aa in range(0,m,2):
                for bb in range(1,m,2):
                    ka,kb=dk[aa,sa,target],dk[bb,sb,target]
                    if not 120<abs(ka)<4300 or not 120<abs(kb)<4300:continue
                    O=np.array([ov[aa,sa,target],ov[bb,sb,target]])
                    probes=np.linspace(-width/2,width/2,7)
                    det=np.array([2*np.pi*((hi[h]-lo[s])*probes[:,None]+(hi[h]-lo[target])*probes[None,:])/.299792458 for h,s in ((aa,sa),(bb,sb))])
                    for L in (.6,1.,1.5,2.,3.,4.5,6.):
                        approx=2/np.pi if abs(abs(ka)-abs(kb))*L<.65 else 4/np.pi**2
                        peak=O**2*approx**2*(L/10)**2*pitch/4000
                        for chirp in (0.,1.55):
                            if chirp:
                                flat=np.minimum(1.,np.pi/(np.maximum(.05,np.max(abs(det),axis=(1,2)))*chirp*L))
                                gross=float(min(peak*flat))
                            else:
                                signal=np.sinc(det*L/(2*np.pi))**2
                                gross=float(min(peak/np.mean(1/np.maximum(1e-10,signal),axis=(1,2))))
                            gross*=10**(-.76*L/10*max(0,k//2-1)/10)
                            if gross>1e-7:rows.append((gross,(sa,sb,target,aa,bb),L,chirp))
    ranks=sorted(rows,reverse=True)
    return [next(y for y in ranks if y[3]==c) for c in (0.,1.55) if any(y[3]==c for y in ranks)]

def grating(ka,kb,L,ratio=1.,sweep=(0.,0.),sections=9):
    N=math.ceil(L/.0005);dz=L/N;z=(np.arange(N)+.5)*dz-L/2
    d=np.sign(np.cos(ka*z+sweep[0]*z*z/L)+ratio*np.cos(kb*z+sweep[1]*z*z/L+.49));d[d==0]=1
    F=1<<(int(math.ceil(math.log2(N)))+3);axis=2*np.pi*np.fft.fftshift(np.fft.fftfreq(F,d=dz));H=np.fft.fftshift(np.fft.ifft(d,n=F))*F/N
    H*=np.exp(1j*axis*(dz/2-L/2))*np.sinc(axis*dz/(2*np.pi))
    def lookup(z):return np.interp(z,axis,H.real,left=0.,right=0.)+1j*np.interp(z,axis,H.imag,left=0.,right=0.)
    edges=np.flatnonzero(np.diff(d));minimum=(np.diff(np.r_[-1,edges,N-1])).min()*dz*1000
    averaged=[]
    for w in (ka,kb):
        exact=d*np.exp(1j*w*z)*np.sinc(w*dz/(2*np.pi))
        averaged.append(np.array([np.mean(exact[idx]) for idx in np.array_split(np.arange(N),sections)]))
    return lookup,minimum,averaged

def chart(g,trip,L,k=64,pitch=25.,ratio=1.,exact=False,chirp=0.):
    sa,sb,i,pa,pb=trip;ov=g['ov'];dk=g['dk'];lo=g['gL'];hi=g['gH'];w,h,e=g['geometry'];A=(pa,sa,i);B=(pb,sb,i)
    v=(np.arange(k)-(k-1)/2)*pitch/1000;vhi=np.unique((v[:,None]+v).round(10));offset=np.add.outer(np.arange(k),np.arange(k))
    half=np.array([np.pi*(k-1)*pitch/1000/.299792458*(abs(hi[h]-lo[s])+abs(hi[h]-lo[i])) for h,s in ((pa,sa),(pb,sb))])
    H,domain,segments=grating(dk[A],dk[B],L,ratio,sweep=chirp*half)
    @lru_cache(maxsize=32)
    def btab(lam,m):
        f=299.792458/lam;fvec=vhi if lam==L_HIGH else v;out=[]
        for dv in fvec:
            x=299.792458/(f+dv);a=mode(x,w,h,e,m)
            if a is None:raise ValueError('A mode cuts off inside the occupied grid')
            out.append(2*np.pi*1000*a[0][0]/x)
        return np.array(out)
    def det(a):
        high,s,t=a
        if exact:return btab(L_HIGH,high)[offset]-btab(L_LOW,s)[None,:]-btab(L_LOW,t)[:,None]
        return dk[a]+2*np.pi/.299792458*((hi[high]-lo[s])*v[None,:]+(hi[high]-lo[t])*v[:,None])
    def power(a):return ov[a]**2*abs(H(det(a)))**2*(L/10)**2*pitch/4000
    p=[power(a) for a in (A,B)];center=[float(ov[a]**2*abs(H(dk[a]))**2*(L/10)**2*pitch/4000) for a in (A,B)]
    equivalent=[float(1/np.mean(1/np.maximum(1e-18,v))) for v in p];min_power=[float(np.min(v)) for v in p]
    want={tuple((zz,min(u,v),max(u,v))) for zz,u,v in (A,B)};bad=[]
    for high in range(g['m']):
        for x,y in combinations_with_replacement(range(g['n']),2):
            if (high,x,y) in want or (x+y+high)%2:continue
            # Either an illuminated pump sees an occupied low mode, or two
            # occupied low modes can seed an unprogrammed high mode.
            if not((high in (pa,pb) and (x in (sa,sb,i) or y in (sa,sb,i))) or (x in (sa,sb,i) and y in (sa,sb,i))):continue
            a=(high,x,y);z=float(np.max(power(a)));bad.append((z,a))
    bad.sort(reverse=True);act=max(min_power);badbound=math.sqrt(bad[0][0]/max(1e-22,min(min_power))) if bad else 0.
    uniform=[];segerr=[];packed=[]
    for a,gain in zip((A,B),segments):
        delta=det(a)-dk[a];expect=np.sinc(delta*L/(2*np.pi));actual=H(det(a))/H(dk[a]);uniform.append(float(np.max(abs(actual-expect))))
        cnt=len(gain);centers=((np.arange(cnt)+.5)/cnt-.5)*L
        relative=gain/np.mean(gain)
        model=(np.exp(1j*delta[...,None]*centers)@relative)/cnt*np.sinc(delta*L/(2*np.pi*cnt))
        segerr.append(float(np.max(abs(model-actual))));packed.append([[float(z.real),float(z.imag)] for z in relative])
    return dict(geometry_um=list(g['geometry']),modes=dict(signal_A=sa,signal_B=sb,idler=i,high_A=pa,high_B=pb),
         horizontal_modes=(g['n'],g['m']),length_mm=L,native_teeth=k,pitch_ghz=pitch,pole_amplitude_ratio=ratio,
         min_domain_um=float(domain),chirp_multiplier=chirp,wavenumbers_rad_mm=[float(dk[A]),float(dk[B])],ng_low=lo.tolist(),ng_high=hi.tolist(),
         slope_center_per_pj=center,native_harmonic_mean_slope_per_pj=equivalent,worst_native_slope_per_pj=min_power,
         peak_sinc_model_difference=uniform,segmented_model_peak_error=segerr,center_normalized_section_fields=packed,
         peak_parasitic_over_weakest_wanted_field=badbound,
         strongest_parasitic=dict(high_low_low=bad[0][1],slope=bad[0][0]) if bad else None,explicit_parasite_triplets=len(bad),
         signalB_walk_ps=(lo[sb]-lo[sa])*L/.299792458,idler_walk_ps=(lo[i]-lo[sa])*L/.299792458,
         pumpA_walk_ps=(hi[pa]-lo[sa])*L/.299792458,pumpB_walk_ps=(hi[pb]-lo[sa])*L/.299792458,
         score=min(equivalent)*10**(-.76*L/10*max(0,k//2-1)/10)/(1+4*badbound+max(segerr)),frequency_dependent_EIM=exact)

def run(count=80):
    path=HERE/'duplex-material.jsonl';status=HERE/'duplex-material-status.json';old=json.loads(status.read_text()) if status.exists() else {'geometries':0,'ranked':[]};i=old['geometries'];ranked=old['ranked'];gen=qmc.Halton(3,scramble=True,seed=617019);gen.fast_forward(i)
    with path.open('a',buffering=1) as f:
        for vv in gen.random(count):
            w=round(1.4+4.4*vv[0],3);h=round(.3+.56*vv[1],3);e=round(h*(.34+.66*vv[2]),3);g=geom(w,h,e);i+=1
            if g is None:continue
            for k,pitch in [(32,25.),(64,25.)]:
                for _,trip,L,chirp in possibilities(g,k,pitch):
                    try:r=chart(g,trip,L,k,pitch,exact=False,chirp=chirp)
                    except ValueError:continue
                    f.write(json.dumps(r,separators=(',',':'))+'\n');ranked.append(r)
            ranked=sum((sorted([x for x in ranked if x['native_teeth']==K and 'segmented_model_peak_error' in x],key=lambda z:-z['score'])[:6] for K in (32,64)),[])
    verified=[]
    for r in ranked:
        g=geom(*r['geometry_um']);m=r['modes'];trip=tuple(m[t] for t in ('signal_A','signal_B','idler','high_A','high_B'))
        try:verified.append(chart(g,trip,r['length_mm'],r['native_teeth'],r['pitch_ghz'],exact=True,chirp=r.get('chirp_multiplier',0.)))
        except ValueError:continue
    status.write_text(json.dumps(dict(geometries=i,ranked=ranked,verified=verified),indent=1)+'\n')
    return dict(artifact=path.name,geometries=i,exact_leaders=len(verified))
