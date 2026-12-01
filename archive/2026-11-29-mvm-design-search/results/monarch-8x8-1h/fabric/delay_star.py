"""Broadband star with cooperative pumps and the exact finite signal-guard alternative."""

from itertools import product
import numpy as np

from crt_fabric import router_fir
from layout_frontier import rect_area
from footprint import V_MM_PER_PS, delay_area, write
from transition import matrix, angle


def compile_star(w):
    n=64; pcount=8
    pumps=np.zeros((pcount,pcount,2*n-1),complex)
    exterior=inside=0.
    for d in range(2*n-1):
        for p in range(pcount):
            ins=np.arange(p,n,pcount)
            outs=d-ins
            ok=(outs>=0)&(outs<n)
            H=np.exp(-2j*np.pi*np.outer(outs,np.arange(pcount))/n)/np.sqrt(pcount)
            target=np.zeros(pcount);target[ok]=w[outs[ok],ins[ok]]
            pumps[:,p,d]=H.conj().T@target
            check=H@pumps[:,p,d]
            exterior+=np.linalg.norm(check[~ok])**2
            inside+=np.linalg.norm(check[ok]-target[ok])**2
    norm=np.linalg.norm(w)**2
    values=dict(native_basis_rms=np.sqrt(inside/norm),outside_basis_rms=np.sqrt(exterior/norm),
                relative_pump_energy=np.linalg.norm(pumps)**2/norm)
    assert max(values['native_basis_rms'],values['outside_basis_rms'],
               abs(values['relative_pump_energy']-1))<1e-12
    return pumps,values


def packet(x,w,pumps,edge,gate_edge,jitter_ps,seed,copies=2,passive_input=False,samples=1024):
    """Signal capture starts T-4.375ps and ends 2T, a 44.375ps working length.

    T/64 carrier skew is carried by the signal transit, so nonlinear addition
    and the terminal star have exactly one common generation window. Capture
    edge and accumulated per-hop timing errors give two independent stress
    axes. Applying a uniform temperature shift would be correlated, not IID.
    """
    n=64; b=8; T=40.;D=T*(b-1)/n
    assert samples%n==0
    t=np.arange(samples)/samples
    native=np.fft.ifft(x,n=samples)*samples
    if copies==2:
        if passive_input:
            dup=np.tile(native/2,2)
            scale=.5
        else:
            dup=np.r_[native*np.cos(angle(T*t,edge,0)),native*np.sin(angle(T*(t+1),edge,0))]/np.sqrt(2)
            scale=1/np.sqrt(2)
        routed=router_fir(dup,8,samples)
        # Center the available (T+5ps) plateau around the required (T+4.375ps)
        # guard; nominal .3125ps extra at either end. Pump spectral phase below
        # separately compensates the known temporal origin.
        anchor=1-(T/8-D)/(2*T)
    elif copies==3:
        # Three coherent passive copies are an intentionally disclosed
        # higher-loss guard sensitivity. Splitting + passive summation gives
        # 1/3 field per period for a strict temporal copy.
        scale=1/3
        routed=router_fir(np.tile(native*scale,3),8,samples)
        anchor=1.5
    else:raise ValueError(copies)
    start=anchor-D/T;end=anchor+1
    # The three-copy case has room to capture more than the required window
    # and settle both bank switches before the first active interaction.
    margin=(.3125 if copies==2 else 10.)/T
    ti=np.arange(routed.shape[-1])/samples
    switch_in=np.sin(angle(T*ti,gate_edge,T*(start-margin)-T))
    switch_out=np.cos(angle(T*ti,gate_edge,T*(end+margin)-T))
    routed*=switch_in*switch_out
    nidx=np.arange(n)
    qidx=np.arange(2*n-1)
    # Change the matrix frame so input carrier phase at the selected anchor is
    # removed for every n. This can be done directly at compile time for W.
    if abs(anchor-round(anchor))>1e-14:
        # A compiled coefficient in the rotated frame is equivalent to W
        # pre-multiplied by the diagonal phase on the input. Recompile complex
        # values directly; the public compile_star audit tests signed real W.
        phase=np.exp(2j*np.pi*nidx*anchor)
        pumps=np.zeros_like(pumps)
        for p in range(b):
            ins=np.arange(p,n,b); out=qidx[:,None]-ins
            valid=(out>=0)&(out<n)
            target=w[np.clip(out,0,n-1),ins]*phase[ins]*valid
            for i in range(b):
                pumps[i,p]=np.sum(np.exp(2j*np.pi*i*out/n)*target,axis=1)/np.sqrt(b)
    final=np.zeros(samples,complex)
    rng=np.random.default_rng(seed)
    # Static phase reference (optical-carrier phase) is calibrated separately.
    # The timing perturbations model residual per-hop envelope/group-delay
    # error with the center native frequency rephased.
    for p in range(b):
        deltas=np.r_[0.,np.cumsum(rng.normal(0,jitter_ps/T,7))]
        for i in range(b):
            e=deltas[(i-p)%b];d=i/n
            sample=(anchor+t-d-e)*samples
            signal=(np.interp(sample,np.arange(routed.shape[-1]),routed[p].real)
                    +1j*np.interp(sample,np.arange(routed.shape[-1]),routed[p].imag))
            signal*=np.exp(2j*np.pi*31.5*e)
            prog=pumps[i,p]*np.exp(-2j*np.pi*qidx*d)
            pulse=np.fft.ifft(prog,n=samples)*samples
            final+=pulse*np.conj(signal)/np.sqrt(b)
    true=np.fft.ifft(w@x,n=samples)*samples
    actual=final/scale
    return np.linalg.norm(actual-true)**2,np.linalg.norm(true)**2,np.vdot(true,actual)


def timing_report():
    rows=[]
    rng=np.random.default_rng(8472)
    for kind in ('gaussian','hadamard','aligned'):
        w=matrix(kind,345792,64)
        pumps,basis=compile_star(w)
        for panel,xs in (('white',rng.normal(size=(3,64))),('aligned',[np.ones(64)]),
                         ('basis',np.eye(64)[::16])):
            for edge,load_edge,jitter,copies,passive in (
                        (0,0,0,2,False),(.5,.5,0,2,False),(1.5,1.5,0,2,False),
                        (4,4,0,2,False),(8,8,0,2,False),(33,33,0,2,False),
                        (0,0,.005,2,False),(0,0,.025,2,False),(0,0,.1,2,False),
                        (1.5,1.5,.025,2,False),(1.5,1.5,.025,2,True),
                        (0,4,0,3,True),(0,8,0,3,True)):
                rr=[packet(x,w,pumps,edge,load_edge,jitter,400+u,copies,passive)
                    for u,x in enumerate(xs)]
                err,energy,overlap=np.sum(rr,axis=0)
                gain=abs(overlap)/energy.real
                rows.append(dict(matrix=kind,panel=panel,input_splice_edge_ps=edge,
                    signal_load_edge_ps=load_edge,hop_group_jitter_ps=jitter,input_copies=copies,
                    passive_input=passive,finite_rms=np.sqrt(err.real/energy.real),
                    extra_observed_gain_db=20*np.log10(gain),**basis))
    write('moving-delay-waveform.csv',rows)


def area_report():
    rows=[]
    for lap,g,bun,mode in product((120,150,160,180,200,240,1000/3),(1.9,4.,11.),
                                    (False,True),('idler-delay no wrap','idler-delay fixed fold',
                                       'idler-delay active combiner fold','signal-delay long packet')):
        base=rect_area(8,8,64,lap,g,bun,'coarse-global',False)
        if base is None:continue
        gate=g*.25
        # Fractions of a mm are differences from a shared feeder, not eight
        # separately constructed spirals. Charge an independent 0.10mm-wide
        # differential routing corridor at each nonzero port as a sensitivity.
        small_lines=np.arange(8)*40/64*V_MM_PER_PS
        short_area=.1*np.sum(small_lines)
        fixed_fold=.60/7+gate+delay_area(40*V_MM_PER_PS,1)
        active_fold=2*gate+delay_area(40*V_MM_PER_PS,1)
        add={'idler-delay fixed fold':fixed_fold,'idler-delay active combiner fold':active_fold}.get(mode,0)
        hop_area=0.
        if mode=='signal-delay long packet':
            # Hop telescoping makes seven signal segments longer by Δ and
            # one wrap segment shorter by 7Δ. Bundled spirals have equal
            # track lengths, so the bundle follows the shortest segment and
            # the seven longer paths need local 8Δ equalizing corridors.
            free=lap*V_MM_PER_PS-(5+g+1.8+3)
            step=40*V_MM_PER_PS/64
            if free<7*step:continue
            if bun:
                hop_area=delay_area(free-7*step,8)+7*8*step*.1-delay_area(free,8)
            else:
                hop_area=(7*delay_area(free+step,1)+delay_area(free-7*step,1)
                          -8*delay_area(free,1))
        area=base['dedicated_sites_mm2']-1.08+.60+short_area+add+hop_area
        rows.append(dict(mode=mode,lap_ps=lap,gate_mm=g,bundled=bun,
            dedicated_mm2=area,pic_pump_endpoints=16,base_8_to_1_tree_area_mm2=.6,
            modeled_tree_excess_peak_db=1.2,tree_levels=3,
            short_differential_area_mm2=short_area,wrapper_terminal_mm2=add,
            torus_hop_equalization_increment_mm2=hop_area,
            data_window_ps=44.375 if mode.startswith('signal') else 40.,
            idler_window_ps=40.))
    write('delay-star-area.csv',rows)


if __name__=='__main__':timing_report();area_report()
