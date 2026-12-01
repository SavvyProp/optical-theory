"""Terminated distributed optical release. Only occupied native windows need isolation."""
import json
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import routing as rt
from search import summarize


@lru_cache(maxsize=256)
def response(length,group,duration,n):
    f=np.fft.rfftfreq(n,duration/n)
    ghz=f*1000.
    loss=(.26*(1+1j)*np.sqrt(ghz)+.008*ghz)*np.log(10)/200
    source=1/(1+1j*ghz/110.)
    z=(np.arange(16)+.5)*length/16
    base=np.exp(-loss[:,None]*z-2j*np.pi*f[:,None]*(2.23-2.2)*(z-length/2)/.299792458).mean(axis=1)
    j=np.arange(group)
    return length/23*source*base*np.exp(-loss[None,:]*j[:,None]*(length+.5))


def pulse(length,group,slot,k,margin,edge,trim=False):
    duration=k*slot
    n=2048; dt=duration/n; times=(np.arange(n)-n//2)*dt
    H=response(length,group,duration,n)
    wanted=rt.T_PS+9*(rt.CARD['ng_high']-rt.CARD['ng_idler'])/.299792458+3.
    width=wanted+edge+margin
    target=np.clip((width/2-abs(times))/edge+.5,0.,1.)
    # Raised-cosine transition with zero first derivatives at the endpoints.
    target=.5-.5*np.cos(np.pi*target)
    h0=length/23
    spectrum=np.fft.rfft(target)*H.conj().mean(axis=0)/(np.mean(abs(H)**2,axis=0)+(.024*h0)**2)
    drive=np.clip(np.fft.irfft(spectrum,n=n),-8,8)
    electrode=np.fft.irfft(H*np.fft.rfft(drive),n=n,axis=1)
    cross=np.sin(np.pi/2*electrode)**2
    inside=abs(times)<=wanted/2
    # All dark release states sampled during each other physically occupied loop word.
    at=np.mod(times+slot/2,slot)-slot/2
    blocked=(abs(at)<=wanted/2)&~inside
    if trim:
        on=.5*(electrode[:,inside].max(axis=1)+electrode[:,inside].min(axis=1))
        off=.5*(electrode[:,blocked].max(axis=1)+electrode[:,blocked].min(axis=1))
        factor=1/(on-off)
        # Adjust overlap of each site downward. Raise common RF amplitude
        # to the largest requested sensitivity and include its delivered power.
        boost=max(1.,float(factor.max()))
        if np.min(factor/boost)<.6 or np.max(abs(drive))*boost>8:
            return dict(extinction_db=-100.)
        drive*=boost
        cross=np.sin(np.pi/2*((electrode-off[:,None])*factor[:,None]))**2
    else:boost=1.
    active_leak=float((1-cross[:,inside]).max())
    dark_leak=float(cross[:,blocked].max())
    return dict(energy_pj=float(dt*np.sum(drive**2)/50/.65),peak_v=float(abs(drive).max()),
                inside_crosstalk_power=active_leak,blocked_crosstalk_power=dark_leak,
                extinction_db=-10*np.log10(max(active_leak,dark_leak,1e-15)),width_ps=width,
                site_count=group,active_field_residual=np.sqrt(active_leak),source_amplitude_boost=boost)


def main(trim=False):
    rec=[]
    for k in (4,8):
        s=8//k
        for length in (4.5,6.,9.,12.,15.,18.):
            # The local gate sits in the loop. Enforce the section time plus real electrode and access.
            minps=(s*(9*rt.CARD['ng_idler']/rt.C_MM_PS+1.8/rt.V)+(1.5+length)/rt.V)
            for target_slot in (120.,150.,180.,209.,240.):
                slot=np.ceil(max(target_slot,minps)/2)*2
                for g in (1,2,3,4,6,8,11,12,16,22):
                    choices=[]
                    for edge in (8.,16.,26.,40.,60.,90.):
                        for margin in (8.,20.,36.):
                            if edge+margin>1.8*(slot-rt.T_PS-7.):continue
                            x=pulse(length,g,slot,k,margin,edge,trim)
                            if x['extinction_db']<25.:continue
                            rem=132%g
                            n=132//g
                            other=pulse(length,rem,slot,k,margin,edge,trim) if rem else None
                            if other and other['extinction_db']<25:continue
                            cost=8*1000/rt.MACS*(n*x['energy_pj']+(other['energy_pj'] if other else 0))
                            deskew=(g-1)*(length+.5)*2.23/2.2
                            total=(n*g*(g-1)+rem*(rem-1))*(length+.5)*2.23/2.2
                            choices.append(dict(local_fj_mac=cost,edge_ps=edge,margin_ps=margin,deskew_longest_mm=deskew,
                                                deskew_total_mm=total,sites_per_driver=g,rf_drivers=n+bool(rem),
                                                k=k,s=s,slot_ps=slot,electrode_mm=length,issue_ns=k*8*slot/1000,
                                                inferred_field_leakage_into_new_group=max(x['active_field_residual'],other['active_field_residual'] if other else 0),
                                                **x))
                    if choices:
                        rec.append(min(choices,key=lambda e:e['local_fj_mac']))
        (HERE/('rf-per-site-calibrated.json' if trim else 'rf.json')).write_text(json.dumps(rec,indent=2)+'\n')
    print('eligible shared-RF geometries',len(rec))

if __name__=='__main__':
    main('--trim' in sys.argv)
