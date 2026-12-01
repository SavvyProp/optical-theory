"""Open-boundary scalar bend-resonance calculation for the retiming spirals.

The archived area geometry uses 250-um minimum bend radii. The straight
slab EIM indices are transplanted into the conformal first-order bend
potential. Airy solutions match both interfaces. The outward Hankel-like
Bi+i Ai wave supplies the open radiation boundary beyond the outer caustic.
"""
from functools import lru_cache
from pathlib import Path
import json,sys,math
import numpy as np
from scipy.special import airy,airye
from scipy.optimize import root
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'intermodal'))
from guide import materials,mode,slab

def logder(z,scale,side):
    if z.real>7.:
        A,Ap,B,Bp=airye(z);ze=2*z**1.5/3
        if side=='left':return -scale*Ap/A
        ratio=np.exp(-ze-abs(ze.real));return -scale*(Bp+1j*Ap*ratio)/(B+1j*A*ratio)
    A,Ap,B,Bp=airy(z)
    return -scale*(Ap/A if side=='left' else (Bp+1j*Ap)/(B+1j*A))

@lru_cache(maxsize=20000)
def bend(lam,w,h,e,m,radius):
    straight=mode(lam,w,h,e,m);high,low=materials(lam);outer=slab(lam,h-e,high,low,0)
    if straight is None:return dict(guided=False)
    n0=outer[0] if outer else low;n1=straight[1][0];beta0=straight[0][0]*2*np.pi/lam
    k0=2*np.pi/lam;L,R=-w/2,w/2
    kin,kout=n1*k0,n0*k0;si=(2*kin**2/radius)**(1/3);so=(2*kout**2/radius)**(1/3)
    def sol(beta,send=False):
        z=lambda b,k,s,x:(b*b-k*k)/s**2-s*x
        left=logder(z(beta,kout,so,L),so,'left');right=logder(z(beta,kout,so,R),so,'right')
        def mat(x):
            a,ap,b,bp=airy(z(beta,kin,si,x));return np.array([[a,b],[-si*ap,-si*bp]])
        coeff=np.linalg.solve(mat(L),np.array([1.+0j,left]));u=mat(R)@coeff
        if send:return u[1]-right*u[0],coeff,left,right
        v=u[1]-right*u[0];return [v.real,v.imag]
    fit=root(lambda a:sol(a[0]+1j*a[1]),[beta0,1e-12],tol=1.e-11);beta=complex(*fit.x);err=np.max(abs(np.asarray(sol(beta))))
    if err>1e-6:return dict(guided=True,root_residual=float(err),solution_verified=False)
    dB=8.685889638*max(0.,beta.imag)*1000
    return dict(guided=True,solution_verified=True,straight_beta_per_um=beta0,real_delta_beta_per_um=beta.real-beta0,beta_imag_per_um=beta.imag,radiation_db_per_mm=dB,
        outer_barrier_um=.5*radius*((beta.real/kout)**2-1)-R,root_residual=float(err))

def run():
    cards={};f=HERE/'joint-wide-guards.json';x=json.load(f.open());
    for key,rank in [('2-2-64-25-TE01-optimistic',0),('2-2-64-25-TE01-optimistic',1)]:cards[key+':'+str(rank)]=x[key]['finalists'][rank]
    x=json.load((HERE/'unsegmented-scalable-cards.json').open())
    for key in ['2-3-72-25-TE01-optimistic','2-3-96-20-TE01-optimistic']:cards[key+':0']=x[key]['finalists'][0]
    results=[]
    for name,c in cards.items():
        q=c['passive_return'];F=int(name.split('-')[2]);pitch=float(name.split('-')[3]);half=(F-1)*pitch/2000
        for segment in q['width_segments']:
            for frac in (-5.2,-1.,0.,1.,5.2):
                nu=299.792458/1.54+frac*half;lam=299.792458/nu
                for r in (125.,250.,400.,650.,1000.):
                    for m in (0,1):
                        sim=bend(lam,segment['width_um'],q['thickness_um'],segment['etch_um'],m,r);results.append(dict(card=name,segment=segment,fraction_of_halfband=frac,lambda_um=lam,mode=m,radius_um=r,**sim))
    (HERE/'return-bend-radiation.json').write_text(json.dumps(results,separators=(',',':'),allow_nan=False)+'\n')
    for k in cards:
        for r in (250.,650.):
            v=[x for x in results if x['card']==k and x['radius_um']==r and abs(x['fraction_of_halfband'])<=1 and x.get('solution_verified')];print(k,r,[(round(w['segment']['width_um'],3),round(w['radiation_db_per_mm'],5)) for w in v if w['mode']==1 and w['fraction_of_halfband']==0.],flush=True)

if __name__=='__main__':run()
