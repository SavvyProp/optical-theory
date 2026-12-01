"""Costs and finite-word leakage of folded, arbitrary dot-row accumulators."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import routing as rt
from mux import factored

PORTS=132
K_LIST=(4,8)


def summarize(k,card,method,slot,drives=4.5):
    s=8//k
    mode='replace' if method=='local_active' else 'cancel'
    ref=rt.evaluate(rt.Case(9.,s,8,mode,card,electrode_mm=drives,minimum_slot_ps=slot))
    a=rt.CARDS[card]
    native_loss=ref['per_section_to_next_loss_db']
    excess=ref['extra_loop_db']
    emit=ref['rf_by_bank'].copy()
    local=method in ('local_active','fixed_delay','fixed_raw','fixed_masks','fixed_quiet')
    fr=ref['tau_power']
    old=ref['old_group_field_coefficient']
    issue=ref['schedule_issue_ns']
    sites=ref['sites'].copy()
    price=ref['matrix_pump_fj_mac']/ref['average_precompensation_and_extraction_power']
    # Remove passive boundary cancellation hardware and optical insertion for branches without it.
    if mode=='cancel' and method!='fixed_delay':
        price*=10**(-ref['passive_differencer_extra_loss_db']/10)
        sites.pop('passive_previous_group_cancellation',None)
    old_noise=0.
    extra_matrix=0.
    ext=16-ref['physical_output_banks']
    timed_ports=ref['pump_fiber_ports']+2*ext
    sites['dedicated_front_and_end_amp_plus_land']=ext*(a['area_per_restorer_mm2']+2*a['landing_mm2'])
    if method=='local_active':
        pre=ref['average_precompensation_and_extraction_power']
        fr=1.;old=0.
    elif method.startswith('fixed'):
        remaining=np.arange(7,-1,-1)
        passes=remaining//s
        def cost(tap):
            r=10**(-(s*native_loss+excess)/20)*np.sqrt(1-tap)
            rho=r**k
            series=np.mean(10**((native_loss*remaining+excess*passes)/10)*(1-tap)**(-passes))/tap
            modifier=(1+rho)**2 if method=='fixed_delay' else 1.
            if method in ('fixed_masks','fixed_quiet'):
                # 8 dests share the same input. Program W_g-rho W_(g-1)
                # for g=1..7. 'masks' additionally clears W7 with a ninth visit group.
                modifier+=((8 if method=='fixed_masks' else 7)/8)*rho**2
            return series*modifier,r,rho
        res=minimize_scalar(lambda q:cost(q)[0],bounds=(.01,.99),method='bounded')
        fr=res.x
        pre,r,old=cost(fr)
        if method=='fixed_raw': old_noise=old/np.sqrt(1-old**2)
        if method=='fixed_masks':
            # An additional input replay is required for the last subtracting group.
            # A ninth copy cannot be free. A static split with normalized amplitudes
            # broadcasts 8 data replicas plus one clear replica; the latter needs only
            # rho^2 relative matrix energy. Optimize the data/clear splitter power.
            # Cost = (A/(1-q) + B/q); A contains original 8 replicated inputs;
            # B = rho^2/64 times base for the extra mask in one formerly absent slot.
            A=1+7/8*old**2
            B=old**2/64*10**(8*ref['group_ps']*rt.V*a['passive_db_cm']/100)
            split=np.sqrt(B)/(np.sqrt(A)+np.sqrt(B))
            corrected=(np.sqrt(A)+np.sqrt(B))**2
            pre*=corrected/(1+old**2)
            issue*=9/8
            sites['ninth_replay_delay_and_split']=s*(8*ref['group_ps']*rt.V*a['passive_width_mm']+a['splitter_mm2'])
            price*=10**(a['coupler_db']/10)
        if method=='fixed_quiet':
            # After the eighth output, wait enough empty laps to leave <0.5%
            # previous-vector contribution at the next first output.
            blank=max(0,int(np.ceil(np.log(.005/old)/np.log(r))))
            old_noise=old*r**blank
            issue+=blank*ref['slot_ps']/1000.
    else:
        # Every partial is multiplexed into the native comb exactly once. It is
        # then shuttered and forwarded to one shared time-compressor. This feedforward
        # alternative carries no stored idler through an additional DFG guide.
        sites.pop('idler_loop_return',None)
        sites.pop('idler_native_delay_trim',None)
        mux_gate=rt.train_cost(drives,1,8*k,1,0.,rt.T_PS+4.)[0]
        emit['partial_word_shutter']=1000*mux_gate/rt.MACS
        sites['partial_word_shutter']=drives*a['switch_width_mm']
        price*=10**(a['switch_db']/10)
        stages=int(np.log2(k))
        cost=0.
        # First word of each pair routed through a delay, second through a direct arm.
        # Balanced passive combining port keeps the sum, terminates the difference.
        # Final demux/shutter logic already priced. Short apertures isolate tails.
        for j in range(stages):
            odd_pulses=8*k//2**(j+1)
            cost+=rt.train_cost(drives,1,odd_pulses,1,0.,rt.T_PS+8.)[0]
        emit['shared_temporal_compressor']=1000*cost/rt.MACS
        couplers=stages
        delays=(k-1)*ref['slot_ps']*rt.V
        sites['shared_temporal_compressor']=stages*(drives*a['switch_width_mm']+a['splitter_mm2'])+delays*a['passive_width_mm']
        lengths=sum(2**j for j in range(stages))
        extra_db=stages*(a['switch_db']+a['coupler_db'])+(lengths*ref['slot_ps'])*rt.V*a['passive_db_cm']/20
        # Equal-weight unitary temporal sum |c|=1/sqrt(K); small differential
        # delay corrections applied exactly, term by term, for isotropic W.
        slots=np.arange(k)[::-1]
        loss=10**(slots*ref['slot_ps']*rt.V*a['passive_db_cm']/100)
        pre=k*float(np.mean(loss))*10**(stages*(a['switch_db']+a['coupler_db'])/10)
        pre*=np.mean(10**(np.arange(s)*native_loss/10))
        fr=1.;old=0.
    # Price scales only when the sensing-plane output gain/brightness is held;
    # reuse a weighted cost ratio when comparing with a physical 1,056-guide replay.
    comparison=rt.evaluate(rt.Case(9,8,8,'spatial',card,minimum_slot_ps=180.))
    mat=price*pre
    return dict(method=method,card=card,k=k,serial_per_traversal=s,requested_slot_ps=slot,
                effective_slot_ps=ref['slot_ps'],section_count=ref['installed_sections'],
                matrix_pump_fj_at_reference_gain40_no_front=mat,
                matrix_pump_ratio_to_1056_at_same_gain=mat/comparison['matrix_pump_fj_mac'],
                rf_fj_mac=sum(emit.values()),rf_by_function=emit,
                matrix_and_rf_fj_at_reference_gain40_no_front=mat+sum(emit.values()),occupied_mm2=sum(sites.values()),
                sites=sites,pump_ports=timed_ports,issue_ns=issue,ceiling_tops=2*rt.MACS/(1000*issue),
                matched_tops=2*rt.MACS/(1000*max(issue,6.7)),tap=float(fr),
                previous_group_field_coefficient=float(old),steady_state_unremoved_fraction=float(old_noise),
                after_section_db=native_loss,extra_loop_db=excess)


def wave_trials(k,method,rho,phase_rms=0.,delay_fs=0.,gain_rms=0.,challenge='dense',extraction_residual=0.):
    """Test finite complex idler packets, arbitrary independent coefficient arrays,
    consecutive independent inputs, and exact or deliberately perturbed feedback.
    Filtering/terminal readout is common and linear, allowing late group projection.
    """
    rng=np.random.default_rng(692751)
    n=512; T=rt.T_PS; nfft=4*n; groups=8; vecs=8; r=rho**(1/k)
    rows=np.array([-65,-44,-21,0,17,40,62,65])
    t=np.arange(nfft)/n
    ns=np.fft.fftfreq(nfft,1/n)
    x=(rng.normal(size=(vecs,k,132))+1j*rng.normal(size=(vecs,k,132)))/np.sqrt(2)
    w=(rng.normal(size=(groups,k,len(rows),132))+1j*rng.normal(size=(groups,k,len(rows),132)))/np.sqrt(264)
    if challenge=='cancellation':
        x[:,1::2]=x[:,::2];w[:,1::2]=-w[:,::2]
        # Keep one non-null destination to define a meaningful absolute scaling.
        w[0,1::2]=w[0,::2]
    # Physical dot plus unwanted frequencies. A fixed FIR envelope representing
    # QPM walk-off is shared for the linear recurrence test. Products at
    # p-j contribute to every row independently, including spurs outside native.
    pump=np.zeros((groups,k,len(rows),n),complex)
    js=np.arange(132)-66
    pump[:,:,:, (js% n)]=w
    pump= np.fft.ifft(pump,axis=-1)*n
    sig=np.zeros((vecs,k,n),complex);sig[:,:,(js%n)]=x
    sig= (np.fft.ifft(sig,axis=-1)*n).conj()
    envelope=np.convolve(np.ones(n),np.ones(60)/60)/np.sqrt(132.)
    L=len(envelope); band=np.arange(L)%n
    # Native row filter transforms a row's centered envelope (carrier removed).
    H=factored(ns,[0])[0]
    gate=slice(L,L+n)
    def native(a):
        return np.fft.ifft(a*H,axis=-1)[:,gate]
    def emit(nv,g,j):
        z=np.zeros((len(rows),nfft),complex)
        z[:,:L]=pump[g,j][:,band]*sig[nv,j,band]*envelope
        return np.fft.fft(z,axis=-1)
    errors=[]; dark=[]; relnorm=0.;refnorm=0.;hist=[]
    prev=np.zeros((len(rows),nfft),complex)
    for nv in range(vecs):
        reference=[];measure=[]
        for group in range(groups+int(method=='fixed_masks')):
            clear=group==groups; g=min(group,groups-1)
            wanted=0.
            for j in range(k):
                step=emit(nv,g,j)
                wanted=wanted+step
                if clear: upd=-rho*step
                elif method in ('fixed_masks','fixed_quiet') and group>0: upd=step-rho*emit(nv,g-1,j)
                else: upd=step
                # Linear symmetric transmitter preemphasis of each independently
                # programmable W_rail; removes nominal differential retention.
                upd=upd/r**(k-1-j)
                # Unmodeled loaded gain and delay vary by row and visit, as a
                # sensitivity. Constant phase can be absorbed at compilation.
                amp=np.exp(rng.normal(0,gain_rms,(len(rows),1)))
                couplphase=rng.normal(0,phase_rms,(len(rows),1))
                tg=rng.normal(0,delay_fs*1e-3/T,(len(rows),1))
                ret=r*amp*np.exp(1j*(couplphase-2*np.pi*(ns[None,:]+rows[:,None])*tg))
                prev=ret*prev+upd
            if clear:continue
            got=prev.copy()
            if method=='fixed_delay' and hist:got=got-rho*hist[-1]
            hist.append(prev.copy())
            if method=='local_active': prev*=extraction_residual
            reference.append(native(wanted));measure.append(native(got))
        reference=np.array(reference);measure=np.array(measure)
        error=measure-reference
        relnorm+=np.linalg.norm(error)**2;refnorm+=np.linalg.norm(reference)**2
        if challenge=='cancellation':dark.append(np.linalg.norm(measure[1:])/(np.sqrt(7)*np.linalg.norm(reference[0])))
        errors.append(np.linalg.norm(error)/max(np.linalg.norm(reference),1e-20))
        if method=='fixed_quiet':
            idle=max(0,int(np.ceil(np.log(.005/rho)/np.log(r))))
            prev*=r**idle
    return dict(rms=float(np.sqrt(relnorm/refnorm)),per_vector=errors,
                cancelled_destinations_relative_to_bright=float(np.mean(dark)) if dark else None)


def main():
    methods=('local_active','fixed_raw','fixed_delay','fixed_masks','fixed_quiet','shared_tree')
    entries=[summarize(k,c,m,slot) for k in K_LIST for c in ('low','component')
             for slot in (104.,150.,180.) for m in methods]
    sims=[]
    for k in K_LIST:
        for m in methods[:-1]:
            match=next(e for e in entries if e['k']==k and e['method']==m and e['card']=='component' and e['requested_slot_ps']==180)
            rho=match['previous_group_field_coefficient']
            if m=='local_active':
                rho=10**(-(match['serial_per_traversal']*match['after_section_db']+match['extra_loop_db'])*k/20.)
            for phase,fs,ln in ((0.,0.,0.),(.02,2.,.005),(.05,5.,.015)):
                for challenge in ('dense','cancellation'):
                    result=wave_trials(k,m,rho,phase,fs,ln,challenge)
                    sims.append(dict(k=k,method=m,phase_rad=phase,residual_delay_fs=fs,
                                     log_field_gain_rms=ln,challenge=challenge,**result))
        (HERE/'run.json').write_text(json.dumps(dict(schedules=entries,finite_trials=sims),indent=2)+'\n')
    print('priced',len(entries),'waveform trials',len(sims))

if __name__=='__main__':
    main()
