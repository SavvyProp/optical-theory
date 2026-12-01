"""Propagate a physical 80 ps A/V register across successive 40 ps interaction windows.

The input guard uses a passive equal splitter, one 40 ps delay and a switched
recombiner. Both 40 ps copies are sent at full length. The guard-edge loss is
applied to the true extended pulse. Every newly generated A/V field is written
back to its actual storage interval, including intervals reused on later laps.
"""

import argparse
import copy
import itertools
import numpy as np
from scipy import fft

from dark_auxiliary_fwm import GEOMETRIES, HERE, mask_program
from dark_auxiliary_loaded import HNU_PJ, PORT_PJ, coupling, gaussian
from dark_auxiliary_search import assumptions, save
from dark_common_tone import floor
from dark_parallel_fwm import encounter, evaluate
from dark_single_gate import gate_area


def layout(a):
    if a.common_field_return:
        f=floor(a.width,a.channels,320.)
    else:
        f=gate_area(a.width,a.channels,False)
    g=GEOMETRIES["nominal"]
    dev=f["device_sites_mm2"]
    dev["shared_add_drop_switches_and_two_guard_gates"]-=g.gate_length_mm*g.gate_site_width_mm
    value=dev.pop("shared_add_drop_switches_and_two_guard_gates")
    dev["shared_add_drop_switches_and_one_guard_recombiner"]=value
    base=sum(dev.values())+sum(f["passive_delay_sites_mm2"].values())
    f.update(area_mm2=base*g.routing_multiplier,extra_route_clearance_mm2=(g.routing_multiplier-1)*base,
             switches=f["switches"]-1,guard="Passive equal splitter and 40 ps delay with a single EO mux. "
             "Double-length field is charged through circulating A/V amplifiers; output B retains one "
             "40 ps window, with finite extraction-band assumption.")
    return f


def stage(w,x,a,seed,trim=0.,fresh_input=False):
    n=len(w);c=a.channels;m=n//c;nt=n*a.pad;batches=len(x)
    native_pj=PORT_PJ*getattr(a,"native_photon_scale",1.)
    scale=np.sqrt(native_pj*a.bright)
    rng=np.random.default_rng(seed);native=(np.arange(n)-n//2)%nt;ip=np.arange(1-n,n)%nt
    z=np.exp(2j*np.pi*(n-1-2*(n//2))*np.arange(nt)/nt)
    af=np.zeros((batches,nt),complex)
    if x.shape[-1]==nt:
        af[:]=x*scale/np.sqrt(c)
    else:
        af[:,native]=x*scale/np.sqrt(c)
    onew=fft.ifft(af)*nt
    if c>1:onew=np.broadcast_to(onew,(c,batches,nt)).copy()
    else:onew=onew[None]
    # Center the 2x2 switching edge on arrival of the guard copy.
    t=((np.arange(2*nt)+.5)/nt-1)*40.
    if a.edge_ps:
        angle=.5*np.pi*np.clip(.5+t/a.edge_ps,0.,1.)
        gate=np.where(t<0,np.cos(angle),np.sin(angle))*10**(-a.recombiner_db/20)
    else:gate=np.ones(2*nt)*10**(-a.recombiner_db/20)
    Q=np.concatenate((onew,onew),axis=-1)*gate
    V=np.zeros_like(Q);B=np.zeros((batches,nt),complex)
    if a.noise:
        # Included coherent input noise is shared across both input copies.
        # The dark auxiliary, unused splitter ports and return amplifiers add
        # independent vacuum. Per-sample variance corresponds to nt modes/T.
        common=gaussian(rng,(batches,nt),.5*HNU_PJ*nt) if fresh_input else np.zeros((batches,nt))
        Q+=(np.concatenate((common,common),axis=-1)[None]*gate/np.sqrt(2*c)
            +gaussian(rng,Q.shape,.5*HNU_PJ*nt*(1-a.bright/c)))
        V+=gaussian(rng,V.shape,.5*HNU_PJ*nt)
        B+=gaussian(rng,B.shape,.5*HNU_PJ)
    alpha,beta=coupling(a.pitch,1.)
    custom=getattr(a,"prescribed_masks",None)
    h=(mask_program(w,9) if custom is None else custom).reshape(c,m,-1)*np.sqrt(c)
    rt=.99*10**(-a.reference_db/10) if a.returned else 0.
    rho=a.common_field_return
    active=10**(-(a.guide_db+2*a.interface_db)/10)
    refill=(1-rho*np.sqrt(rt*active))/np.sqrt(1-rho*rho)
    refmult=refill**2 if rho else 1-rt
    er=a.rf*np.sqrt((np.sum(abs(h)**2)/(alpha**2*.25)) /
                    ((1+(m-1)*refmult)*(1+(alpha/beta)**2)/.4))
    es=(alpha/beta)**2*er
    loss=10**(-a.loss_db/10);passive=loss/active
    last_r=np.zeros(batches,complex);last_s=np.zeros(batches,complex)
    taper=10**(getattr(a,"circulating_power_taper_db",0.)/(10*max(m-1,1)))
    inside=copy.copy(a)
    charge=dict(weights=0.,references=0.,inline_gain=0.)
    # Equivalent common carrier shifters relate the physical offset slice to
    # exp(2πi mk/N) on q and to its mirrored logical counterpart on v*.
    for j in range(m):
        offsets=np.arange(c)*m+j
        phq=np.exp(2j*np.pi*(n//2)*offsets/n)
        phv=np.exp(2j*np.pi*(n//2-(n-1))*offsets/n)
        q=np.zeros((c,batches,nt),complex);v=np.zeros_like(q)
        starts=a.pad*offsets
        for l,start in enumerate(starts):
            q[l]=fft.fft(Q[l,:,start:start+nt])*phq[l]/nt
            v[l]=fft.fft(V[l,:,start:start+nt])*phv[l]/nt
        p=np.zeros_like(q);p0=h[:,j]/(alpha*np.sqrt(er));p[:,:,ip]=p0[:,None]
        charge["weights"]+=np.sum(abs(p0)**2)/.25
        r=np.ones_like(B)*np.sqrt(er);s=np.ones_like(B)*np.sqrt(es)
        if rho:
            if j:
                r[:]=rho*np.sqrt(rt)*last_r[:,None]+np.sqrt(1-rho*rho)*refill*np.sqrt(er)
                s[:]=rho*np.sqrt(rt)*last_s[:,None]+np.sqrt(1-rho*rho)*refill*np.sqrt(es)
            charge["references"]+=(refill**2 if j else 1.)*(er+es)/.4
        else:charge["references"]+=np.mean(np.maximum(0.,er-rt*abs(last_r)**2)+np.maximum(0.,es-rt*abs(last_s)**2))/.4
        if a.pump_noise:
            p+=gaussian(rng,p.shape,.5*HNU_PJ)
            for u in (r,s):
                noise=gaussian(rng,u.shape,.5*HNU_PJ)
                if j and rho:noise[:,0]*=np.sqrt(1-rho*rho*rt)
                u+=fft.ifft(noise)*nt
        if c>1 and a.crosstalk:
            for l in range(0,c-1,2):
                p[l],p[l+1]=(np.cos(a.crosstalk)*p[l]+1j*np.sin(a.crosstalk)*p[l+1],
                             1j*np.sin(a.crosstalk)*p[l]+np.cos(a.crosstalk)*p[l+1])
        if getattr(a,"interlap_reference_echo",False):
            # In the logical frame a static pi phase on each A/V return
            # and (-1)^j on the programmed mask preserve both target terms.
            # The unweighted R*S quartet then changes sign on alternate
            # visits. The round-trip signal phase trims are already budgeted.
            inside.reference_pair_leakage=(-1)**j*a.reference_pair_leakage
        y=encounter(q,v,B,p,r,s,z,alpha,beta,inside)
        B=y[2*c];last_r=y[-2,:,0];last_s=y[-1,:,0]
        # All physical circulating rails cross the nonlinear guide even
        # outside the pump overlap. Apply passive guide attenuation there.
        Q*=np.sqrt(active);V*=np.sqrt(active)
        for l,start in enumerate(starts):
            Q[l,:,start:start+nt]=fft.ifft(y[l])*nt/phq[l]
            V[l,:,start:start+nt]=fft.ifft(y[c+l])*nt/phv[l]
        if j+1<m:
            pw=np.mean(np.sum(abs(Q)**2+abs(V)**2,axis=(0,2))/nt+np.sum(abs(B)**2,axis=1))
            charge["inline_gain"]+=(taper/loss-1)*passive*pw/.121
            Q*=np.sqrt(taper/active);V*=np.sqrt(taper/active);B*=np.sqrt(taper/active)
            if a.noise:
                Q+=gaussian(rng,Q.shape,HNU_PJ*(taper/loss-1)*nt)
                V+=gaussian(rng,V.shape,HNU_PJ*(taper/loss-1)*nt)
                B+=gaussian(rng,B.shape,HNU_PJ*(taper/loss-1))
    hardware_filter=getattr(a,"optical_filter",None)
    raw_native=B[:,native]
    before_filter=getattr(a,"gain_before_filter",False)
    raw=(B if before_filter else hardware_filter(B)) if hardware_filter is not None else raw_native
    energy=np.sum(abs(raw)**2,axis=1)
    g0=min(10**(a.gain_cap_db/10),10**(trim/10)/(a.bright*taper**(m-1)))
    gain=g0/(1+(g0-1)*energy/a.sat_pj)
    output=raw/scale*np.sqrt(a.bright*gain[:,None])
    charge["native_amp"]=np.mean((gain-1)*energy)/.121
    if a.noise:output+=gaussian(rng,output.shape,HNU_PJ*np.maximum(gain[:,None]-1,0.)/native_pj)
    if before_filter and hardware_filter is not None:
        output=hardware_filter(output)
    return output,dict(core_fj_mac=sum(charge.values())*1000/n**2,
                       rails_fj_mac={k:v*1000/n**2 for k,v in charge.items()},
                       raw_output_fraction_outside_native=float(1-np.sum(abs(raw_native)**2)/np.sum(abs(B)**2)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("guard","holdout","trim","complex"));mode=p.parse_args().mode
    if mode=="guard":
        opts=(dict(edge_ps=e,common_field_return=r,complex=iq)
              for e,r,iq in itertools.product((0.,1.5,12.),(.0,.65),(False,True)))
    elif mode=="trim":
        opts=(dict(bright=f,rf=p,trim_db=t,common_field_return=.65)
              for f,p,t in itertools.product((.32,.45),(.5,.9),(.12,.22)))
    else:
        opts=(dict(seed=s,common_field_return=r,complex=mode=="complex",inputs=12,calibrate=8)
              for s,r in itertools.product((261137,261143,261151),(.0,.65)))
    doc=dict(complete=False,rows=[]);path=HERE/f"finite-guard-{mode}.json"
    for options in opts:
        settings=dict(width=64,channels=2,bright=.45,rf=.75,trim_db=.19,crosstalk=.01,
                      edge_ps=1.5,recombiner_db=.03,inputs=6,calibrate=6)
        settings.update(options);settings["returned"]=bool(settings["common_field_return"])
        a=assumptions(**settings)
        row=evaluate(a,stage);row["floorplan"]=layout(a)
        lap=320 if a.returned else 480
        row["calculated_vector_rate_million_s"]=1e6/(lap*(a.width//a.channels+1))
        row["clearing_slot"]=1
        doc["rows"].append(row);save(path,doc)
    doc["complete"]=True;save(path,doc)
