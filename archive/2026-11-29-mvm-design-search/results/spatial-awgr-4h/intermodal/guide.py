"""Scalar effective-index screen of a same-polarization, odd-pump DFG guide.

The laterally even TE0 and odd TE1 registers share one nonlinear core. Their
product can drive an odd high-frequency mode, while either self-product is even.
This is a geometry-dependent proposal. Modal transfer, loss, group velocities
and nonlinear coefficients must be checked with a vector solver or measured.
"""
from dataclasses import dataclass,asdict
from functools import lru_cache
from pathlib import Path
import json
import math
import numpy as np
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
C=299792458.
EPS0=8.8541878128e-12
L_LOW=1.54
L_HIGH=L_LOW/2

def sell(lam,numer,denom):
    u=lam*lam
    return math.sqrt(1+sum(b*u/(u-c) for b,c in zip(numer,denom)))

def materials(lam):
    return (sell(lam,(2.9804,.5981,8.9543),(.02047,.0666,416.08)),
            sell(lam,(.6961663,.4079426,.8974794),(.0684043**2,.1162414**2,9.896161**2)))

def slab(lam,width,core,clad,m):
    if width<=0 or core<=clad:return None
    a=width/2;v=2*np.pi*a/lam*math.sqrt(core**2-clad**2);br=m*np.pi/2
    if v<=br+1e-9:return None
    u=brentq(lambda x:x-br-math.acos(min(1.,x/v)),br,min(v,br+np.pi/2),xtol=2e-13)
    n=math.sqrt(core**2-(u*lam/(2*np.pi*a))**2)
    return n,u,math.sqrt(max(0,v*v-u*u)),a

def shape(z,sol,odd):
    n,u,w,a=sol
    core=np.sin(u*z/a) if odd else np.cos(u*z/a)
    tip=math.sin(u) if odd else math.cos(u)
    tail=tip*np.exp(-w*np.maximum(0,abs(z)/a-1))*(np.sign(z) if odd else 1.)
    y=np.where(abs(z)<=a,core,tail)
    return y/math.sqrt(np.trapezoid(y*y,z))

@lru_cache(maxsize=200000)
def mode(lam,width,height,etch,m):
    high,low=materials(lam)
    inside=slab(lam,height,high,low,0)
    outside=slab(lam,height-etch,high,low,0)
    if inside is None:return None
    lateral=slab(lam,width,inside[0],outside[0] if outside else low,m)
    if lateral is None:return None
    return lateral,inside

def ng(lam,w,h,e,m):
    dw=.0002*lam
    a,b=mode(lam-dw,w,h,e,m),mode(lam+dw,w,h,e,m)
    if a is None or b is None:raise ValueError('cutoff near native carrier')
    return mode(lam,w,h,e,m)[0][0]-lam*(b[0][0]-a[0][0])/(2*dw)

def geom(w,h,e):
    small=[mode(L_LOW,w,h,e,m) for m in range(3)]
    high=[mode(L_HIGH,w,h,e,m) for m in range(7)]
    if small[1] is None or small[2] is not None or high[1] is None:return None
    n0,n1,n2=small[0][0][0],small[1][0][0],high[1][0][0]
    q=2*np.pi*(n2/L_HIGH-(n0+n1)/L_LOW)
    if abs(q)<1e-12:return None
    period=2*np.pi/abs(q)
    if period<1.5 or period>45:return None
    x=np.linspace(-8.,8.,512);y=np.linspace(-3.,3.,256)
    low=[shape(x,a[0],m%2) for m,a in enumerate(small[:2])]
    highx=[None if a is None else shape(x,a[0],m%2) for m,a in enumerate(high)]
    ly=shape(y,small[0][1],False);hy=shape(y,high[0][1],False)
    in_y=np.trapezoid(ly*ly*hy*(abs(y)<=h/2),y)
    # Core-only nonlinear overlap is conservative for an etched residual LN slab.
    in_x=np.trapezoid(low[0]*low[1]*highx[1]*(abs(x)<=w/2),x)
    inv_area=(in_x*in_y)**2*1e12  # m^-2
    dg=25e-12*(2/np.pi)
    omega=2*np.pi*C/(L_HIGH*1e-6)
    efficiency=2*omega**2*dg**2*inv_area/(n0*n1*n2*EPS0*C**3)*1e-4
    npar=[ng(L_LOW,w,h,e,0),ng(L_LOW,w,h,e,1)]
    ngp=ng(L_HIGH,w,h,e,1)
    parasitic=[]
    for m,sol in enumerate(high):
        if sol is None:continue
        for a,b in ((0,0),(0,1),(1,1)):
            if (m,a,b)==(1,0,1) or (m+a+b)%2:continue
            nlow=[n0,n1]
            det=2*np.pi*(sol[0][0]/L_HIGH-(nlow[a]+nlow[b])/L_LOW)-q
            area=np.trapezoid(low[a]*low[b]*highx[m]*(abs(x)<=w/2),x)
            try:g=ng(L_HIGH,w,h,e,m)
            except ValueError:continue
            parasitic.append(dict(high=m,a=a,b=b,mismatch_per_mm=det*1000,
                                  signed_overlap_ratio=area/in_x,ng_high=g))
    return dict(width_um=w,height_um=h,etch_um=e,period_um=period,grating_wavevector_per_mm=q*1000,effective_area_um2=1e12/inv_area,
                eta_sfg_lossless_Wcm2=efficiency,ng_signal=npar[0],ng_idler=npar[1],ng_high=ngp,
                slow_light=False,parasites=parasitic,high_horizontal_modes=sum(a is not None for a in high))

def main():
    rows=[]
    for h in np.round(np.arange(.30,.85,.025),4):
        for depth in (.35,.5,.65,.8,1.):
            for w in np.round(np.arange(.55,2.801,.025),4):
                try:r=geom(float(w),float(h),float(h*depth))
                except ValueError:continue
                if r:rows.append(r)
    tmp=HERE/'geometries.tmp'
    tmp.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rows))
    tmp.replace(HERE/'geometries.jsonl')
if __name__=='__main__':main()
