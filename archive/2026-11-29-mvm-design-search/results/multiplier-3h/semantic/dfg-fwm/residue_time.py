"""Polyphase time sorter and coherent stripe recombination around loaded BS-FWM.
Time is in fractions of one native 40 ps frame. Short-pulse Fourier coefficients
are photon-energy normalized per mode, so shortening is charged in the unit
rotation energy and a linear, lossless sorter preserves each native coefficient.
"""
from math import ceil,pi,sqrt,log2
import numpy as np
from nyquist import prep
from bs_modes import relative,record,BRIGHTNESS
from bounded_stress import map_vectors
from bs_blocks import matrices
from temporal_depletion import one_layer
from distribute import stationary,EU,RET


def sort_check(n,L):
    rng=np.random.default_rng(816); x=rng.normal(size=n)+1j*rng.normal(size=n)
    K=ceil(n/L);t=np.arange(8*K)/(8*K*L); j=np.arange(n)
    parts=np.exp(2j*pi*(t[None,:,None]+np.arange(L)[:,None,None]/L)*j)@x
    sorted_t=np.fft.fft(parts,axis=0)/sqrt(L)
    expected=np.array([sqrt(L)*np.exp(2j*pi*t[:,None]*j[r::L])@x[r::L] for r in range(L)])
    return dict(max_sort_error=float(np.max(abs(sorted_t-expected))),
                integrated_photon_energy_ratio=float(np.mean(np.sum(abs(sorted_t)**2,axis=0))/(L*np.linalg.norm(x)**2)))


def prep_layer(w,b,L,k,guard,adapt,loss_bit):
    m,n=w.shape;K=ceil(n/L); wp=np.pad(w,((0,0),(0,K*L-n)))
    alpha=np.array([np.linalg.norm(wp[:,i::L])**2 for i in range(L)])
    if not adapt:alpha[:]=1
    alpha/=sum(alpha); guard=ceil(guard/L); cap=b*K+guard
    # Time demux, short DFT, optics on input, then output sum/packet expansion.
    # Base guide+routes 1.3 dB as in the other flat Bragg records.
    extra=loss_bit*log2(L); eta=10**(-(.5+extra/2)/10)
    masks=[]; mat=np.zeros_like(wp,dtype=complex)
    for i,a in enumerate(alpha):
        if a<=1.e-18:raise ValueError('Omit physically zero-energy stripes explicitly.')
        z=prep(wp[:,i::L],np.eye(K),b,cap,k*sqrt(a),False,extra)
        z['intrans']=eta;mat[:,i::L]=z['H'];masks.append(z)
    G=k*k*m*10**((1.3+extra)/10)
    return dict(w=w,masks=masks,alpha=alpha,H=mat[:,:n],g=G,b=b,L=L,K=K,cap=cap,n=n,m=m,extra=extra)


def apply(p,x,pre,epi,life,field_model=None):
    L=p['L']; K=p['K'];m=p['m'];n=p['n'];b=p['b'];G=p['g'];eps=epi/L
    masks=p['masks']; allparts=[part for z in masks for part in z['parts']]
    ws,ref=stationary(allparts,eps,life);ng=ceil(m/b);nh=ceil(285.7/(40/L)); visits=len(ws)
    xp=np.pad(x,((0,0),(0,K*L-n))); y=np.zeros((len(x),m),complex);yl=y.copy()
    program=0;min_surv=1;worst_inv=0;refmean=0;shape=[]
    for i,(a,z) in enumerate(zip(p['alpha'],masks)):
        _,own=stationary(z['parts'],eps,life)
        if field_model is None:
            v,vlin,stat=one_layer(z,xp[:,i::L],pre,eps,life,'weight',reference_scale=ref/own)
        else:v,vlin,stat=field_model(i,z,xp[:,i::L],pre,eps,life,ref/own)
        # one_layer's mode scaling already includes sqrt(alpha) from common
        # output combiner (post_l = alpha_l*G/pre). No extra gain per branch.
        y+=v;yl+=vlin; ww=ws[i*ng:(i+1)*ng]
        matched=min(1,stat['mean_regular_matched_weight_energy_ratio']);shape.append(matched)
        program+=sum(ww)*(1+(life-1)*(1-RET*matched))/life
        refmean+=min(1,stat['mean_regular_matched_ref_energy_ratio'])/L
        min_surv=min(min_surv,stat['worst_mode_matched_weight_energy_ratio'])
        worst_inv=max(worst_inv,stat['max_integrator_invariant'])
    warm=visits*ref*(1-RET*refmean)
    burst=min(nh,visits*life);cold=ref*(burst+(visits*life-burst)*(1-RET*refmean))/life
    amp=EU*((pre-1)*np.mean(np.sum(abs(x)**2,axis=1))+(1-pre/G)*np.mean(np.sum(abs(y)**2,axis=1)))/.121
    return y,yl,dict(steady_pump_amp_elec_pj=float((program+warm)/.25+amp),burst_pump_amp_elec_pj=float((program+cold)/.25+amp),
           min_weight_power_modal_ratio=float(min_surv),average_weight_power_modal_ratio=float(np.mean(shape)),max_steps_invariant=worst_inv,
           ref_short_pj=ref,max_mean_control_mw=float((ref+max(ws))*1000/(40/L)),inflight_reference_heads=nh,
           amp_pj=amp,programme_delivered_pj=float(program),ref_warm_delivered_pj=float(warm))


def data(n,m,L,case,seed=82):
    rg=np.random.default_rng(seed+n+19*m);stress=np.ones(n)
    if case=='stripe' and L>1:stress[np.arange(n)%L!=0]=0
    if case in ('ones','stripe') and m==n:
        w=map_vectors(stress,stress,rg,False);v=map_vectors(stress,stress,rg,False)
    else:
        w,v=matrices(n,m,seed)
        if case=='weighted' and L>1:
            w[:,np.arange(n)%L!=0]*=.03;v[:,np.arange(m)%L!=0]*=.03
            w/=np.linalg.norm(w,axis=1)[:,None];v/=np.linalg.norm(v,axis=1)[:,None]
    reg=rg.normal(size=(5,n))+1j*rg.normal(size=(5,n));x=np.vstack([reg,stress]);sc=np.maximum.reduce([np.max(abs(t),axis=1) for t in (x,x@w.T,x@w.T@v.T)])
    x/=np.maximum(1.,sc)[:,None];return w,v,x


def run(n,m,b,L,k,guard,adapt,loss_bit,case,drives,seed=82):
    w,v,x=data(n,m,L,case,seed);a=prep_layer(w,b,L,k,guard,adapt,loss_bit);d=prep_layer(v,b,L,k,guard,adapt,loss_bit)
    pre=max(1.,a['g']/100,d['g']/100);h,q=a['H'],d['H']; truth=x@w.T@v.T
    sig=lambda P,H:1.58*((pre-1)/pre)*(H@H.conj().T)+1.58*(P['g']/pre-1)*np.eye(P['m'])
    cov=q@sig(a,h)@q.conj().T+sig(d,q); noise=float(np.sqrt(np.trace(cov).real/(n*BRIGHTNESS)))
    rows=[]
    for epi,life in drives:
        yy,yl,z=apply(a,x,pre,epi,life);zz,zl,s=apply(d,yy,pre,epi,life)
        assert relative(yl,x@h.T)<1e-6 and relative(zl,yy@q.T)<1e-6
        cost=1000/(2*n*m);rows.append(dict(pi2_pj_40ps=epi,weight_life=life,ordinary=relative(zz[:-1],truth[:-1]),stress=relative(zz[-1],truth[-1]),
             max_native_amplitude=float(max(np.max(abs(x)),np.max(abs(x@w.T)),np.max(abs(truth)))),
             warm_partial_fj_mac=(z['steady_pump_amp_elec_pj']+s['steady_pump_amp_elec_pj'])*cost,
             burst_partial_fj_mac=(z['burst_pump_amp_elec_pj']+s['burst_pump_amp_elec_pj'])*cost,
             max_mean_control_mw=max(z['max_mean_control_mw'],s['max_mean_control_mw']),first=z,second=s))
    sz=lambda P:(P['cap']+P['K']-2)*L*.025+(L-1)*.025
    return dict(n=n,m=m,L=L,b=b,k=k,guard=guard,adapt=adapt,loss_db_per_bit_total=loss_bit,case=case,mask_native_slot_teeth=max(a['cap'],d['cap']),
           whole_raw_span_thz=max(sz(a),sz(d)),in_slot_delay_ps=40*(1-1/L),gate_clock_ghz=L*25,
           input_DFT_two_by_two=int(L*log2(L)/2),output_add_two_by_two=L-1,output_expand_two_by_two=L-1,
           first_guides_all_fully_parallel=ceil(m/b)*L,first_guides_time_interleaved=ceil(m/b),first_visits=ceil(m/b)*L,
           first_min_folded_guides=1,first_full_packets_serialized=ceil(m/b),first_useful_MAC_per_visit=n*m/(ceil(m/b)*L),
           first_control_addresses_programmed=ceil(m/b)*L*a['cap'],first_alpha=[float(x) for x in a['alpha']],
           pre_gain_db=float(10*np.log10(pre)),max_post_gain_db=float(10*np.log10(max(a['g'],d['g'])/pre)),
           undepleted_basis=relative(q@h,v@w),noise_native_rms=noise,numerical_sort=sort_check(n,L),tested=rows)


def main():
    rows=[];drives=[(.3,17),(1.,1),(1.,17),(3.,17),(8.1923,17)]
    for n,m,b in ((23,31,2),(32,32,3),(64,64,2)):
        for L in (1,2,4,8):
            for case in ('dense','ones','stripe','weighted'):
                if case in ('ones','stripe') and n!=m:continue
                if case in ('stripe','weighted') and L==1:continue
                for adapt in ((False,True) if case=='weighted' else (False,)):
                    rows.append(run(n,m,b,L,1.65,16,adapt,.4,case,drives))
    record(30,parent=[18,28,29],name='Lossless time-slice DFT sorter for native residue-class short-pulse Bragg matrix operators',
      construction='A time router directs L adjacent T/L pieces of one optical native packet onto L arms. Delay align and apply a fixed spatial DFT to these L equally spaced samples. Output r exactly holds sqrt(L) times the original teeth j=r mod L over T/L. Retune the write-mask carrier per residue to put generated coarse idlers on the same grid. Each row group consumes L short distinct mask visits and a fixed normalized coherent sum. A 1-to-L power splitter and T/L delays repeat the common coarse-output envelope coherently to fill T. The output binary coarse-to-native compactor from 029, WDM group merge and signed native postboost complete the port. Input/public width can be arbitrary by padding fewer than L inactive dark coordinates. Compare equal partial weights vs W-specific optical combiner power fractions proportional to total stripe weight energy. W×X repeats for independent columns; public native W×x exactly for ideal programmable transfer.',
      hypothesis='Losslessly channelizing residue classes with only time routers, fixed spatial couplers and delays could remove high-crest signals before the first nonlinear guide, while preserving native optical ports and compressed-pulse pump accounting. Physical time router and output coherent sum replace front-end nonlinear frequency translations, including their pump loading.',
      falsifier='Check finite time DFT and energy conservation directly, validate the complete matrix on all basis inputs in undepleted mode, then solve four loaded fields for two unrelated dense matrices and six independently supplied columns whose input/hidden/output coordinates are bounded. Compare powerful all-ones and single-stripe stress and different column-stripe energy distributions. Count only n×m MACs per public stage.',
      constraints='Fixed total gain κ²m/η is divided across two physical boosts capped at 20dB each. Distinct pools for every stored mask, stationary identical short reference energy across all groups, and 285.7ps in-guide travel create L-dependent reference heads. Short unit-rotation energy scales precisely with T/L when peak power and effective length stay fixed. Matched-return model for held masks, .8dB+guide return and 99% mode survival precede measured single-pass depletion. .4dB total excess loss per binary level, its even division between upstream/downstream, ideal zero-overhead gates and perfect temporal alignment are sensitivities. Switching energy, output exact native compactor, spectral sidelobes of isolated edges, loading of subsequent translations, inter-packet interference, Kerr phase, clock/comb generation and control budgets are unresolved. Per-stripe full raw span includes carrier offsets but excludes inter-group steering as J=1 in 029. Noise is a separate two-stage 5dB-NF ASE field estimate. True spectral routing and guard/window costs need further checks.',tested=rows)

if __name__=='__main__':main()
