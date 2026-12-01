"""Velocity echo in a fixed single-tone degenerate-band DFG conjugator.

TE0 and TE1 at the same low carrier exchange physical mode labels between
uniform, coherently poled sections. The retained signal and mirror therefore
alternate fast and slow group velocities. The high pump stays in its original
mode. All three fields propagate and deplete; swapping two occupied low
modes is unitary before its charged insertion, phase and isolation errors.
No extra high-frequency image pump is invented for any internal segment.
"""
import numpy as np
from tile_packet import propagate

def uniform_head(o,src,idler,high):
    c=o.c;F=o.fs;v=len(src);m=o.m;J=c['head_echo_segments'];C=c.get('image_cells',2);steps=c.get('image_rk_steps',3);block=J*C;sl=slice(F,2*F)
    if o.gap and not c.get('temporal_iq',False) and c.get('head_echo_mix_db',-80)>-80:
        raise ValueError('For spectrally separated swapped carriers, finite parasitic mixing requires a larger multi-carrier frame')
    field=np.zeros((3,v,m,3*F),complex);field[0,:,:,sl]=src;field[1,:,:,sl]=idler;field[2,:,:,sl]=high;s,i,p=field
    w=c['pitch']/1000;di=c['image_idler_walk_ps'];dp=c['image_pump_walk_ps']-.5*di;beta=c.get('image_gdd_fs2',0.)*(2*np.pi*c['pitch']*1e-6)**2
    std=J%2/J;ps=np.exp(2j*np.pi*o.extf_in*(-di/2)*w*std/2);pi=np.exp(2j*np.pi*o.extf_out*(di/2)*w*std/2);pp=np.exp(2j*np.pi*o.extfreq*dp*w/2)
    s=o.filt(s,ps);i=o.filt(i,pi);p=o.filt(p,pp)
    l=o.pre_tau**(.5/block);h=o.pump_tau**(.5/block);lp=10**(-c.get('head_echo_low_db',.4)/20);hp=10**(-c.get('head_echo_high_db',.15)/20)
    qside=o.filt;mix=10**(c.get('head_echo_mix_db',-40.)/20);unit=np.sqrt(1-mix*mix);angle=c.get('head_echo_phase_rad',.015);phi=np.exp(1j*c.get('head_echo_coupler_phase',.4))
    Dp=np.exp(-1j*np.pi*o.extfreq*dp*w/block)
    for seg in range(J):
        sign=(-1)**seg;Ds=np.exp(.25j*beta*o.extf_in**2/block+1j*np.pi*o.extf_in*.5*di*sign*w/block);Di=np.exp(.25j*beta*o.extf_out**2/block-1j*np.pi*o.extf_out*.5*di*sign*w/block)
        for _ in range(C):
            s=np.ascontiguousarray(qside(s,Ds)*(l/block));i=np.ascontiguousarray(qside(i,Di)*(l/block));p=np.ascontiguousarray(qside(p,Dp)*(h/block))
            propagate(s.size,s,i,p,steps);s=qside(s,Ds)*(block*l);i=qside(i,Di)*(block*l);p=qside(p,Dp)*(block*h)
        if seg+1<J:
            # The finite isolation of a modal swap leaks original absolute
            # frequencies. Envelopes use centers 0 and -fmax, separated by the
            # selected high-pump offset; translate into the companion frame.
            carrier=np.exp(2j*np.pi*o.fmax*np.arange(3*F)/F)
            s,i=lp*(unit*s-phi.conjugate()*mix*i*carrier),lp*np.exp(1j*angle)*(unit*i+phi*mix*s*carrier.conj())
            p*=hp
    return qside(s,ps)[:,:,sl],qside(i,pi)[:,:,sl],qside(p,pp)[:,:,sl]
