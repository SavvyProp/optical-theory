"""Delivered optical gate trace for the archived 50-ohm paired MZI driver."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

from folding import _device_pulse
sys.path.append(str(Path(__file__).resolve().parents[1]/'2026-11-29-mvm-design-search/results/spatial-awgr-4h/parametric'))
from rf_drive import Electrode

@lru_cache(maxsize=32)
def field_trace(mm, width, group=2):
    q=Electrode(mm,group=group,vpi_length=23.,desired_ramp=4.5)
    dt=.125
    ns=2048
    time=(np.arange(ns)-ns/2)*dt
    freq=np.fft.rfftfreq(ns,dt)
    ghz=1000*freq
    loss=(q.skin*(1+1j)*np.sqrt(ghz)+q.dielectric*ghz)*np.log(10)/200
    z=(np.arange(32)+.5)*mm/32
    transfer=[]
    for i in range(group):
        dist=i*(mm+q.pitch_extra)+z
        prop=np.exp(-loss[:,None]*dist-2j*np.pi*freq[:,None]*(q.nrf-q.nopt)*(z-mm/2)/.299792458)
        transfer.append(mm/q.vpi_length*prop.mean(axis=1)/(1+1j*ghz/q.bw))
    transfer=np.asarray(transfer)
    target=np.clip((width/2-abs(time))/q.desired_ramp+.5,0,1)
    inverse=transfer.conj().mean(axis=0)/((abs(transfer)**2).mean(axis=0)+(q.ridge*mm/q.vpi_length)**2)
    drive=np.clip(np.fft.irfft(np.fft.rfft(target)*inverse,n=ns),-q.vlimit,q.vlimit)
    swings=np.fft.irfft(transfer*np.fft.rfft(drive),n=ns)
    expected=_device_pulse(mm,group,group,width)
    pj=float((drive**2).sum()*dt/50/q.efficiency)
    if not np.isclose(pj,expected['wall_pj'],rtol=1e-11):
        raise ValueError('Paired RF waveform did not match its electrical meter.')
    crossings=[]
    for trace in swings:
        possible=np.flatnonzero((trace[:-1]<.5)&(trace[1:]>=.5)&(time[:-1]<0))
        i=possible[np.argmin(abs(time[possible]+width/2))]
        crossings.append(time[i]+dt*(.5-trace[i])/(trace[i+1]-trace[i])+width/2)
    return time-np.mean(crossings),np.sin(np.pi*swings/2),expected
