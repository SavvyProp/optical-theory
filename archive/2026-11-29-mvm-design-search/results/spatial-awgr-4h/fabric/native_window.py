"""Finite comb envelopes shared by both sides of an optical MVM.

A translated comb refers to the same smooth optical envelope on every carrier.
The average energy of its individual modal basis functions is unity. A minimum
nonzero transmission preserves injectivity and bounds the diagnostic dual basis.
"""
import numpy as np

def envelope(u,c):
    width=c.get('native_window_ps',0.)*c['pitch']/1000
    if width<=0:return np.ones_like(u,dtype=float)
    floor=c.get('native_window_floor',.45)
    if not 0<floor<=1 or not 0<width<.5:raise ValueError('Use a positive comb envelope with a sub-half-period taper.')
    fract=np.mod(u,1.);d=np.minimum(fract,1-fract)
    win=floor+(1.-floor)*np.sin(.5*np.pi*np.clip(d/width,0,1))**2
    avg=(1.-2*width)+2*width*(floor**2+floor*(1-floor)+3/8*(1-floor)**2)
    return win/np.sqrt(avg)

def power_condition(c):
    floor=c.get('native_window_floor',1.) if c.get('native_window_ps',0.)>0 else 1.
    return 1/(floor*floor)
