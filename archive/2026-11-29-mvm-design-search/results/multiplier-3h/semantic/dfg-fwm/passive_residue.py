"""L-tap continuous comb interleaver with actual neighboring native frames.
All mixed fields are integrated over the full forty-ps native interval.
"""
from math import ceil,pi,sqrt,log2
import numpy as np
from residue_time import data,prep_layer
from distribute import stationary,EU,RET
from temporal_depletion import solve
from bs_modes import relative,record


def FIR(x,prev,L,D,cp):
    # D is sample count per short 1/L-th interval, over one complete packet.
    n=x.shape[1];j=np.arange(n);t=np.arange(L*D)/(L*D);arms=[]
    for k in range(L):
        u=t-k/L;old=u < -cp-1e-12
        phase=np.exp(2j*pi*np.outer(u,j));field=x@phase.T
        if np.any(old):field[:,old]=prev@np.exp(2j*pi*np.outer(u[old]+1+cp,j)).T
        arms.append(field)
    # FIR sum with phase +rk/L selects public index j=r mod L.
    z=np.fft.ifft(np.stack(arms,axis=1),axis=1)
    return z*np.exp(-2j*pi*np.outer(np.arange(L),t))[None,:,:]


def stage(p,x,prev,pre,epi,life,cp):
    L=p['L'];m=p['m'];n=p['n'];K=p['K'];b=p['b'];G=p['g'];parts=[s for z in p['masks'] for s in z['parts']];ws,ref=stationary(parts,epi,life)
    D=len(parts[0][2]);N=D*L;fields=FIR(x,prev,L,D,cp);out=np.zeros((len(x),m),complex);lin=out.copy();invmax=0;wm=rm=0.;idx=0
    for i,z in enumerate(p['masks']):
        for g,(f,norm,pn,ht) in enumerate(z['parts']):
            nr=min(b,m-g*b);d=sqrt(EU*f*z['intrans']*pre)*fields[:,i];pump=np.tile(pn,L);wp=sqrt(ws[idx])*abs(pump)/norm
            a,w,q,inv,_=solve(abs(d),wp,np.full(N,sqrt(ref)),pi/epi);invmax=max(invmax,inv)
            take=(K-1+np.arange(nr)*K)*L;read=sqrt(G/pre*p['alpha'][i]*10**(-z['info']['loss_db']/10)/z['intrans']/EU)
            out[:,g*b:g*b+nr]+=np.fft.fft(a*np.exp(1j*(np.angle(d)+np.angle(pump))),axis=1)[:,take]/N*read
            lin[:,g*b:g*b+nr]+=np.fft.fft(d*np.tile(ht,L),axis=1)[:,take]/N*read
            shape=min(1.,float(np.mean(np.mean(w*wp,axis=1)**2)/ws[idx]**2));wm+=ws[idx]*(1+(life-1)*(1-RET*shape))/life
            rm+=min(1.,float(np.mean(np.mean(q,axis=1)**2)/ref))/len(ws);idx+=1
    h=min(8,len(ws)*life);fund=ref*(h+(len(ws)*life-h)*(1-RET*rm))/life
    amp=EU*((pre-1)*np.mean(np.sum(abs(x)**2,axis=1))+(1-pre/G)*np.mean(np.sum(abs(out)**2,axis=1)))/.121
    # Data and controls held during a prefix. This is a transparent sensitivity
    # for controls that operate throughout the extended period; real gated
    # injection and long-delay survival can have different costs.
    return out,lin,dict(main_frame_pj=(wm+fund)/.25+amp,active_prefix_control_and_amp_pj=((wm+fund)/.25+amp)*(1+cp),
            mean_max_mw=float((max(ws)+ref)/.04),inv=invmax)


def test(n,b,L,case,epi,life,cp):
    w,v,x=data(n,n,L,case);a=prep_layer(w,b,L,1.65,16,False,.30);d=prep_layer(v,b,L,1.65,16,False,.30)
    pre=max(1.,a['g']/100,d['g']/100);pr=np.roll(x,1,axis=0);pr[0]*=-1
    y,yl,s=stage(a,x,pr,pre,epi,life,cp);oldy=np.roll(y,1,axis=0);oldy[0]*=-1
    z,zl,q=stage(d,y,oldy,pre,epi,life,cp);truth=x@w.T@v.T
    D=64;I=np.eye(n,dtype=complex);F0=FIR(I,0*I,L,D,cp);Fm=FIR(0*I,I,L,D,cp);keep=(np.arange(a['K'])*L);target=np.fft.fft(F0+Fm,axis=2)/(D*L)
    if cp+1e-12>=1-1/L:assert relative(yl,x@a['H'].T)<2e-5 and np.max(abs(Fm))<1e-10
    t=np.linspace(-cp,0,max(2,int(4096*cp)),endpoint=False);cpinput=np.sum(abs(x@np.exp(2j*pi*np.outer(np.arange(n),t)))**2,axis=1)/len(t)*cp
    return dict(n=n,b=b,L=L,case=case,epi40_pj=epi,weight_life=life,cyclic_prefix_fraction=cp,source_symbol_ps=40*(1+cp),
           minimum_input_guard_for_one_pass_ps=40*(1-1/L),prefix_extra_input_energy_fraction=float(np.sum(cpinput)/np.sum(abs(x)**2)),
           sorter_previous_frame_leak_energy_per_basis=float(np.sum(abs(Fm)**2)/(D*L*n)),
           ideal_periodic_sorter_reference=float(np.mean(abs(target[:,:,keep])**2)),
           single_linear_with_neighbor=relative(yl,x@w.T),loaded_regular=relative(z[:-1],truth[:-1]),loaded_target=relative(z[-1],truth[-1]),
           partial_steady_burst_fj_mac=(s['main_frame_pj']+q['main_frame_pj'])*1000/(2*n*n),
           partial_if_all_active_over_prefix_fj_mac=(s['active_prefix_control_and_amp_pj']+q['active_prefix_control_and_amp_pj'])*1000/(2*n*n),
           max_control_mw=max(s['mean_max_mw'],q['mean_max_mw']),basis_loaded_model='two independent native matrices, 6 bounded inputs with varying previous symbol',
           couplers_radix_interleaver_tree=2*(L-1),independent_delays=L-1,first_parallel_guides=L*ceil(n/b),first_visits=L*ceil(n/b),
           folded_serial_full_duration_slots=L*ceil(n/b),output_coherent_sums_per_group=L-1,raw_physical_source_union=L*a['cap'],
           no_active_short_input_output_time_router=True)


def main():
    rows=[]
    for n,b in ((16,2),(32,3),(64,2)):
        for L in (2,4,8):
            for case in ('dense','ones'):
                for ep,life,cp in ((1.,17,0.),(1.,17,.5*(1-1/L)),(1.,17,1.-1/L),(1.,1,1.-1/L),(.3,17,1.-1/L)):
                    rows.append(test(n,b,L,case,ep,life,cp))
    record(33,parent=[30,31],name='Static delay interleaver with full-duration parallel Bragg stripes and explicit intersymbol interference',
      construction='Use a tree of unbalanced MZIs to make the L-channel FIR residue sorter y_r(t)=L⁻¹ Σ_k exp(2πirk/L) x(t−kT/L). For a continuous periodic comb it selects exactly j=r mod L at unchanged T-long energy normalization. Keep this period fully illuminated in each of L rails, then combine their coarse results with fixed normalized spatial couplers before the native compactor and boost. This eliminates the 030 input/router and reverse short-to-long time multiplexer while increasing physical pulse energy and guide occupancy by L at the same peak nonlinear coupling. The ceiling of arbitrary useful multiplications per guide remains n m / (L ceil(m/B)).',
      hypothesis='Static all-pass interferometers remove the finite-slew time routers, but their nonzero group delay overlaps independent successive X. An explicit cyclic extension can restore steady-tone sorting without pretending its time, optical energy and cascaded regeneration are free.',
      falsifier='Nonideal case computes the actual delayed waveform from one current and one independent prior native frame before solving four-wave mixing over every sample in a full 40ps. Derive exact minimum cyclic prefix max delay T(1−1/L); verify first-layer interference vanishes only after enough extension. Compare zero/half/full prefix, fresh/17 reuse, full vs lower pump coupling. Report actual extra prefix input photons and 1+cp operating-cost sensitivity. Cascaded module assumes separately produced stage-2 prefix from the recovered native coefficients; outside steady-state this regeneration requires a buffer, delayed copy and switching or an input prefix that grows with cascade depth.',
      constraints='Output restoration still requires measured passive filters/shifts or active writer. At the native interface a T+CP waveform must be regenerated with the identical shape by every stage, or framed sender must include a CP composer. Prefix regeneration overhead is missing. Using a cyclic pulse extension just once for an arbitrary number of passive delay stages is invalid because each stage consumes part of the steady interval. L independent simultaneous rails or their time-serial occupancy are both counted. Per-entry time-domain power matching, Kerr, closed pumps and support controls remain sensitivities; terminal native optical gain has the same two amplification placements as 030.',tested=rows)
if __name__=='__main__':main()
