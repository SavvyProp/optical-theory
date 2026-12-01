"""Divide the fixed reciprocal boundary converter into physically loaded scalar-pump visits."""
import json
from datetime import datetime,timezone
import numpy as np
from coherent_bands import OUT,dense,fit,relative
from packed_columns import main_cell
from multimode_load import SCALE
from subvisits import cheap_counts,HNU_DATA,HNU_IDLER

def use_boundary(v,prev,p,k,servo,first,short):
    q=v.astype(complex)*SCALE;a=prev.astype(complex)*SCALE
    target=np.pi/(2*k);pump=0.;gain=0.;max_dev=0.;max_phi=0.
    # Photon flux normalized by the same .032/pJ calibration as the main solver.
    def rhs(q,a,p):return -p.conjugate()*a,p*q,-np.vdot(q,a)
    def advance(t,d,step):return tuple(x+step*y for x,y in zip(t,d))
    for j in range(k):
        if first and j==0 or (not short and j==0):
            pump+=target**2;p=complex(target)
        else:
            T=.99*10**(-.8/10)
            if servo=='fixed_gain':
                pump+=abs(p)**2*(1-T)
            elif servo=='scalar_energy':
                pump+=max(0,target**2-T*abs(p)**2);p=target*np.exp(1j*np.angle(p))
            else:
                pump+=max(0,target**2-T*abs(p)**2);p=complex(target)
        t=(q,a,p);steps=max(3,int(np.ceil(44/k)));dt=1/steps
        for _ in range(steps):
            f=rhs(*t);g=rhs(*advance(t,f,dt/2));h=rhs(*advance(t,g,dt/2));l=rhs(*advance(t,h,dt))
            t=tuple(x+dt*(a1+2*a2+2*a3+a4)/6 for x,a1,a2,a3,a4 in zip(t,f,g,h,l))
        q,a,p=t
        max_dev=max(max_dev,abs(p-target)/target);max_phi=max(max_phi,abs(np.angle(p)))
        gain+=60000*(HNU_DATA*np.sum(abs(q)**2)+HNU_IDLER*np.sum(abs(a)**2))/SCALE**2*(1-10**(-.5/10))/.121
    return -q/SCALE,a/SCALE,p,dict(pump_fj=pump*1000/(.032*.25),gain_fj=gain,max_pump_vector_deviation=max_dev,max_phase_rad=max_phi)

def route(pg,xs,ys,kb,servo,short,bit,mismatch):
    h,s,k=pg;n=len(xs.T);K=len(xs)
    A=(xs+1j*ys)/np.sqrt(2);V=(xs-1j*ys)/np.sqrt(2);zero=np.zeros(n,complex);p=complex(np.pi/(2*kb));old=None
    xx=[];yy=[];bc=[];cc=[]
    def decode(d,b):xx.append(s*(d+b)/np.sqrt(2));yy.append(-1j*s*(d-b)/np.sqrt(2))
    for j,(u,v) in enumerate(zip(A,V)):
        dnew,b,p,record=use_boundary(v,zero if old is None else old[1],p,kb,servo,j==0,short);bc.append(record)
        if old is not None:decode(old[0],dnew)
        dnew,b,r=main_cell(pg,u,b,bit,mismatch);old=(dnew,b);cc.append(r)
    dout,_,p,r=use_boundary(zero,old[1],p,kb,servo,False,short);bc.append(r);decode(old[0],dout)
    xx=np.stack(xx);yy=np.stack(yy)
    denom=K*2*n**2
    cp=sum(t['main_pump_fj'] for t in cc)/denom
    bp=sum(t['pump_fj'] for t in bc)/denom
    gain=(sum(t['main_gain_fj'] for t in cc)+sum(t['gain_fj'] for t in bc))/denom
    Ein=60000*HNU_DATA*np.sum(abs(xs)**2+abs(ys)**2)
    Eout=60000*HNU_DATA*np.sum(abs(xx)**2+abs(yy)**2)
    other=(Eout*(1-1/s**2)+.5*(Ein+Eout)*(1-10**(-.3/10))*2)/(.121*denom)
    var=(s*s*((sum(k)+2*kb)*(10**(.5/10)-1)+2*(10**(.3/10)-1)+1)-1)/60000
    return xx,yy,dict(core_pump=cp,boundary_pump=bp,all_signal_gain=gain,terminal_routing=other,partial_fj_mac=cp+bp+gain+other,
                      max_boundary_phase=max(t['max_phase_rad'] for t in bc),max_boundary_vector_deviation=max(t['max_pump_vector_deviation'] for t in bc),
                      main_visits=int(sum(k)),boundary_visits_per_finite_pair=kb*(K+1)/K,complex_noise_var=var)

def run():
    rows=[]
    for n in (8,16,24,32):
        rng=np.random.default_rng(875+n);xs=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n));ys=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n))
        mats=dense(n,261126);target=np.concatenate((xs,ys))@mats[0].T@mats[1].T;programs=[]
        for j,w in enumerate(mats):
            h,s,_=fit(w,n,19017+n*97+j,training='unitary',maxiter=450);k0=cheap_counts(h,n,s,'even',True)
            programs.append((h,s,np.maximum(2,2*np.rint(k0*.5/2).astype(int))))
        for kb in (1,2,4,8,16,32):
            for tag,servo,short in [('phase_reference','phase_lock',True),('energy_only','scalar_energy',True),('fixed_gain','fixed_gain',True),
                                ('cold_between_packets','phase_lock',False)]:
                x=xs;y=ys;led=[]
                for pg in programs:
                    x,y,r=route(pg,x,y,kb,servo,short,9,.003);led.append(r)
                det=relative(np.concatenate((x,y)),target);v=led[1]['complex_noise_var']+np.sum(mats[1]**2)/n*led[0]['complex_noise_var']
                noise=np.sqrt(v/np.mean(abs(target)**2))
                rows.append(dict(width=n,boundary_microvisits=kb,scenario=tag,source_teeth=2*n-1,loaded_pair=det,noise=noise,rss_pair=np.hypot(det,noise),
                                 partial_fj_mac=np.mean([a['partial_fj_mac'] for a in led]),stages=led))
        print(n,flush=True)
    data=dict(sequence=29,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='027/010',
       name="Multi-visit scalar-pump fixed frequency translator for both useful-column boundaries",
       construction="Replace each expensive pi/2 fixed preparation/extraction traversal by L chronological pi/(2L) interactions, recirculating both optical fields and the same SINGLE fixed-tone pump. Co-convert a new companion up and a completed independent result down on the same visits. Unlike a shaped weight mask, fixed-tone depletion has only one amplitude and phase to restore. Compare a fixed gain replacing route loss, a scalar energy servo retaining phase, and an ideal reference holding pump phase and energy. No per-tooth waveform projector.",
       hypothesis="The fixed central-tone SFG converter dominates the cold twin-column baseline but has many cheap within-packet reuses even for unrelated consecutive matrices. Restoring a scalar pump could lower energy enough without accumulating unacceptable native field or noise error.",
       falsifier="Propagate all data and idler teeth with one truly finite single-tone pump through each boundary microvisit, plus both loaded main color pairs. Test two independent matrices on four pairs/eight actual signed columns, with 9-bit main pumps and 0.3% overlap mismatch, include both up/down directions, physical .5dB restoration on each of the L passes, and a separate cold-between-packets schedule.",
       assumptions="Two fabricated nonlinear blocks at low rate: fixed scalar translator and distinct multi-pair main waveguide; routed buffers, fixed N-channel reversal network, source gain/phase servo bias, saturation and ASE feedback into actual pump omitted. 60k photons/unit, .032/pJ and 25% wall, .8dB+1% pump return, 12.1% both-color gain for actual loaded signal energy. Noise upper proxy conservatively includes two boundary paths through k weak interactions. No main-weight replay discount across packet pairs. Short adjacent boundary residence requires enough deployed compute occupancy to fill the pipeline. Phase-lock option prices power shortfall and presumes an active single-tone referenced phase shifter whose electrical load is uncosted.",rows=rows)
    (OUT/'proposal-029.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run()
