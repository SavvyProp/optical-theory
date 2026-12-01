"""Calibrated reciprocal EO gate driven by equal RF waves from both ends.

Both optical directions see the mean of the velocity-matched and counter-
propagating optical/RF phase responses. Their common frequency response has
no deep countertravel rectangle zeros in the electronic passband. A bounded
bipolar pre-emphasis of the fixed periodic gate waveform is tested for actual
guard leakage, need for peak swing and squared terminal-voltage integral.
"""
from functools import lru_cache
import numpy as np
from scipy.special import expit

@lru_cache(maxsize=8192)
def design(width,co,back,margin,edge=1.5,bandwidth=100.,maximum=2.3):
    dt=.125;pad=max(100.,back+40.);time=np.arange(-pad,width+pad,dt);freq=np.fft.fftfreq(len(time),dt)
    # tanh gate has the same 10-90 intensity edge definition as the circuit.
    gamma=np.arctanh(1-4*np.arcsin(np.sqrt(.1))/np.pi)
    rise=lambda x:.5*(1+np.tanh(2*gamma*x/edge))
    ideal=rise(time+margin)-rise(time-width-margin);Y=np.fft.fft(ideal)
    rc=(1+1j*freq/(bandwidth/1000/.643594))**-2
    opt=.5*(np.sinc(co*freq)+np.sinc(back*freq));H=rc*opt;lam=.0015
    v=np.clip(np.fft.ifft(H.conj()*Y/(abs(H)**2+lam)).real,-maximum,maximum)
    for j in range(18):
        V=np.fft.fft(v);grad=np.fft.ifft(H.conj()*(Y-H*V)-lam*V).real;v=np.clip(v+.94*grad,-maximum,maximum)
    phys=np.fft.ifft(H*np.fft.fft(v)).real/np.mean(ideal[(time>width*.35)&(time<width*.65)])
    optical=np.sin(.5*np.pi*phys)
    return time,optical,v,dict(physical_length_ps=width,margin_ps=margin,nominal_electronic_3dB_GHz=bandwidth,
        matched_RF_optical_average_ps=co,reverse_RF_optical_average_ps=back,peak_each_terminal_relative_Vpi=float(np.max(abs(v))/2),
        peak_to_peak_each_terminal_relative_Vpi=float((v.max()-v.min())/2),total_two_terminated_normalized_V2_ps=float(.5*np.sum(v*v)*dt),
        preemphasis_bipolar=True)
def qualify(width,co,back,gap,edge=1.5,bandwidth=100.,maximum=2.3,jitter=1.,isolation=30.):
    best=None
    for margin in (1.0,1.5,2.,2.5,3.,3.5,4.,5.,6.):
        ds=design(float(width),float(co),float(back),float(margin),float(edge),float(bandwidth),float(maximum));t,a,v,data=ds
        active=(t>=-jitter)&(t<=width+jitter)
        neighbor=(t<=-gap+jitter)|(t>=width+gap-jitter)
        on=float(np.min(a[active]**2));off=float(np.max(a[neighbor]**2));ok=on>=10**(-.35/10) and off<=10**(-isolation/10)
        z=dict(data,minimum_edge_and_payload_transmission_dB=float(10*np.log10(max(1e-30,on))),maximum_adjacent_slot_leakage_dB=float(10*np.log10(max(1e-30,off))),ok=ok)
        if ok and (best is None or z['total_two_terminated_normalized_V2_ps']<best['total_two_terminated_normalized_V2_ps']):best=z
    return best
