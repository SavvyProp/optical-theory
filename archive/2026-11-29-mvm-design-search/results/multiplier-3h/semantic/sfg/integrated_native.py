"""End-to-end 1 GHz, 17-column SFG/DFG with true pump returns and a loaded native amplifier."""
import json,math
from math import sqrt,pi
import numpy as np
from ordinary_diagonals import layout,flow,packed_band_window_spectrum
from nonlinear_compiler import iterate
from interleaved_loops import clearance_calendar
from physical_terminal import Terminal
from calibrated_return import ControlledBank
from cascade_gain import calibration_gain
from serial_terminal import design
from inverse_program import PHOTON_PJ,PORT_PHOTONS,COUPLING,SOA,relative
from grouped_circular_stress import to_time,depleted
from packed_lanes import tap_guard

class Stage:
    def __init__(self,w,k,l,tm,db,br,sl,eta,route,ext,gate,streams,seed,up=20,feedback_coupler=.72,
                 *,vector_period_ps=1000.,pump_return_loss_db=.8,dfg_pump_histories=1,
                 branch_window_transmission=None,program_layout=layout,terminal_response=None,band_stride=None,
                 shared_ring_switch=False):
        self.w=w;self.n=len(w);self.k=k;self.l=l;self.tm=tm;self.s=streams;self.seed=seed;self.up=up;self.sl=sl
        self.cpl=feedback_coupler;self.br=br;self.ga=10**(db/10);self.ns=self.n*up;self.h=self.n//(k*l);assert self.n%int(k*l)==0
        self.pump_return_loss_db=pump_return_loss_db
        self.dfg_pump_histories=dfg_pump_histories
        self.branch_window_transmission=branch_window_transmission
        self.band_stride=band_stride
        self.band_offset=3*self.n if band_stride is None else band_stride
        self.shared_ring_switch=shared_ring_switch
        self.cs=clearance_calendar(self.h+int(shared_ring_switch),40*(1+(self.h-1)/self.n),12,period=vector_period_ps,db_cm=route)
        self.ct=clearance_calendar(l*tm,40,12,period=vector_period_ps,db_cm=route)
        self.ds=self.cs['extra_db_per_trip'];self.dt=self.ct['extra_db_per_trip'];eps=10**(-ext/20)
        self.th=sqrt(1-eps*eps)*10**(-gate/20);self.leak=eps*10**(-gate/20);self.hop=self.th*self.th
        if terminal_response is None:
            self.u,coef=design(l,eta,tm,.25+self.dt,.08+self.dt,.25+self.dt,.3+self.dt,groups=l)
            terminal_gate_pairs=l*tm
        else:
            self.u,coef,terminal_gate_pairs=terminal_response(self)
        tr=coef.sum()/sqrt(l);rw=coef*sqrt(l)/tr
        self.release_amplitude=1.
        core_exponent=2*self.h
        if shared_ring_switch:
            # One bar-state crossing per lap. After the final nonlinear visit, the
            # idler returns once to the same crossbar and traverses its output shutter.
            self.hop=self.th
            self.release_amplitude=self.th*10**(-(.5+self.ds)/20)
            core_exponent=self.h+1
        g=self.ga*(tr*self.release_amplitude*self.th**(core_exponent+2*terminal_gate_pairs)*10**(-self.ds*(self.h-1)/20))**2
        mk=lambda x:program_layout(x,k,l,g,sl)
        v,h,_=iterate(w.astype(complex),w,lambda x:flow(mk(x),np.eye(self.n),g,sl,rw,br,'rotation',up=up,
                    branch_window_transmission=branch_window_transmission,band_stride=band_stride)[0].T,15,4)
        self.fit=min(h);self.prg=mk(v);self.indices=np.concatenate([np.arange(2*self.n-1)+a*self.band_offset for a in range(l)])
        self.tones=[]
        for seq,ends in self.prg:
            q=to_time(seq,self.ns);self.tones.append((np.concatenate((q,q[:,:up*(self.h-1)]),axis=1),ends))
        self.reset()
    def bank(self,learn=False):
        b=ControlledBank(self.n,self.l,self.up,self.pump_return_loss_db,str(self.cpl),.003,0.,0.,np.random.default_rng(self.seed),controller='mean',learn=learn,known_delay=True)
        b.indices=self.indices;return b
    def reset(self):
        self.j=0;self.dmem={};self.cmem={};self.current=self.bank();self.cold=0.;self.paid=0.
        self.term=Terminal(self.n,self.u,self.tm,self.sl,self.s,self.up,True,.003,self.dt,self.th,self.leak,self.ct,
                           return_loss_db=self.pump_return_loss_db,pump_histories=self.dfg_pump_histories)
    def core(self,x,bank,leaks):
        ring=self.j%self.cs['pipeline_periods'];out=np.zeros((len(x),self.l,self.n),complex)
        base=tap_guard(to_time(x,self.ns)*sqrt(self.br/self.k),self.h-1,self.up,1.5,0.,.3);bank.reset()
        for b,(qs,ends) in enumerate(self.tones):
            key=(b,ring);d=self.th*base.copy();c=np.zeros_like(d)
            if key in self.dmem and leaks:d+=self.leak*self.dmem[key];c+=self.leak*self.cmem[key]
            for m,field in enumerate(qs):
                d,c=bank(d,field,c,self.sl,'depleted')
                if m+1<self.h:
                    d*=self.hop*10**(-(.4+self.ds)/20)
                    c=np.pad(c[:,self.up:],((0,0),(0,self.up)))*self.hop*10**(-(.5+self.ds)/20)
            if leaks:
                vac=self.cs['clearing_slots'];hops=vac+1
                clearing_through=1. if self.shared_ring_switch else self.th**vac
                self.dmem[key]=d*self.leak**hops*clearing_through*10**(-(.4+self.ds)*hops/20)
                self.cmem[key]=c*self.leak**hops*clearing_through*10**(-(.5+self.ds)*hops/20)
            window=c[:,:self.ns]*self.th*self.release_amplitude
            packed_windows=self.branch_window_transmission is not None and self.branch_window_transmission.ndim==3
            if self.branch_window_transmission is not None and not packed_windows:
                window=window*self.branch_window_transmission[b]
            spec=np.fft.fft(window,axis=-1)/self.ns
            for a,end in enumerate(ends):
                ix=np.arange(self.n)+self.n-1+a*self.band_offset
                lane_spec=packed_band_window_spectrum(a,self.n,self.branch_window_transmission[b,a],spec,self.band_stride) if packed_windows else spec
                out[:,a]+=lane_spec[:,ix]*np.exp(-2j*pi*ix*end/self.n)/sqrt(self.k)
        return out
    def train(self,cal):
        trainer=self.bank(True);self.core(cal,trainer,False);self.current.mean=trainer.mean
        return trainer.mean
    def before(self,x,fresh=False):
        if fresh:self.current.store.clear()
        raw=self.core(x,self.current,True);self.cold+=self.current.total[0];self.paid+=self.current.total[1]
        self.j+=1;return self.term.apply(raw)/sqrt(self.br)

def case(n,k,l,tm,db,br,sl,eta,route,ext,gate,seed,profile,sat,cap,nf,calibrated,versions='same',calls=17,streams=3,gain_margin_db=0.,feedback_coupler=.72,stage_factory=Stage,input_profile='signed_real',amplifier_recovery_persistence=.35,probe_profile=None):
    # Each cascaded MVM has its own calibrated output amplifier.
    stage_margins=np.broadcast_to(gain_margin_db,(2,))
    rg=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rg.normal(size=(calls if versions=='fresh' else 1,2,n,n));ws/=np.linalg.norm(ws,axis=-1,keepdims=True)
    if profile=='complex':
        ws=ws+1j*rg.normal(size=ws.shape)/sqrt(n);ws/=np.linalg.norm(ws,axis=-1,keepdims=True)
    if profile in ('correlated','correlated_contractive'):
        ws=.3*ws+.7*ws[:,:,:1,:];ws/=np.linalg.norm(ws,axis=-1,keepdims=True)
    if profile=='orthogonal':ws=np.array([[np.linalg.qr(w)[0] for w in pair] for pair in ws])
    if profile in ('dense_contractive','correlated_contractive'):
        # Represent the exact same matrix direction at unit operator norm.
        # This is a separate interface scaling experiment; re-expansion is
        # not assumed free in an arbitrary-matrix cascade.
        ws=ws/np.linalg.norm(ws,ord=2,axis=(-2,-1),keepdims=True)
    def columns(rng,shape):
        real=rng.uniform(-sqrt(3),sqrt(3),shape)
        if input_profile=='complex_iq':return (real+1j*rng.uniform(-sqrt(3),sqrt(3),shape))/sqrt(2)
        if input_profile=='complex_phase':return np.exp(1j*2*pi*rng.random(shape))
        return real
    xs=columns(rg,(calls,streams,n));nr=np.random.default_rng(seed+459);trrng=np.random.default_rng(seed+722)
    # Change only the held-out vectors. The compiler, training columns and
    # gain calibration continue to use the normal input distribution.
    zeros=[]; zero_input_targets=[]
    probe_rng=np.random.default_rng(seed+6011)
    if probe_profile=="complex_iq":
        xs=(xs+1j*probe_rng.uniform(-sqrt(3),sqrt(3),xs.shape))/sqrt(2.)
    elif probe_profile=="one_hot":
        xs[:]=0.
        flat=xs.reshape(-1,n); inds=np.arange(len(flat))%n
        flat[np.arange(len(flat)),inds]=probe_rng.choice((-1.,1.),len(flat))
    elif probe_profile not in (None,"cancel_one_output"):
        raise ValueError(f"Unsupported held-out probe profile: {probe_profile}")
    err=ref=0.;errors=[];gains=[[],[]];cost=[dict(weight=0.,coldweight=0.,terminal=0.,amp=0.) for _ in range(2)];bias=[[],[]];training_costs=[];phs=[]
    stages=[];amps=[];first_term=None
    for j,col in enumerate(xs):
        if j==0 or versions=='fresh':
            wv=ws[j if versions=='fresh' else 0];new=[];am=[]
            for b,w in enumerate(wv):
                st=stage_factory(w,k,l,tm,db,br,sl,eta,route,ext,gate,streams,seed+31*b+j,feedback_coupler=feedback_coupler);cal=columns(trrng,(24,n));mean=st.train(cal)
                val=columns(trrng,(5,streams,n));pre=np.array([st.before(z,fresh=(versions=='fresh')) for z in val])
                setting,_,make=calibration_gain(n,st.ga,br,sat,cap,amplifier_recovery_persistence,nf,pre,val@w.T,.03)
                phs.append(st.fit);training_costs.append(st.cold)
                st.reset();st.current.mean=mean
                if j and versions=='fresh':
                    st.term=stages[b].term;st.term.time=j
                    st.dmem=stages[b].dmem;st.cmem=stages[b].cmem;st.j=j
                apply_bias=(setting if calibrated else 0.)+stage_margins[b]
                amp=make(apply_bias);bias[b].append(apply_bias)
                # In the fresh-W profile, one physical amplifier persists while
                # only its new per-W gain setpoint changes.
                if j and versions=='fresh':amp.state=np.minimum(amps[b].state,amp.available)
                new.append(st);am.append(amp)
            stages=new;amps=am
        if probe_profile=="cancel_one_output":
            # Project a dense input onto the null space of one row of W2 W1.
            # A common attenuation restores the input code range without
            # disturbing that cancellation. Matrices may be complex.
            indices=(j*streams+np.arange(streams))%n
            rows=(wv[1]@wv[0])[indices]
            col=col-np.sum(col*rows,axis=1)[:,None]*rows.conj()/np.sum(abs(rows)**2,axis=1)[:,None]
            col=col/np.maximum(1.,np.max(abs(col),axis=1,keepdims=True)/sqrt(3))
        target=col@wv[0].T@wv[1].T;z=col
        for b,(st,amp) in enumerate(zip(stages,amps)):
            w=wv[b];local=z@w.T;cp=st.cold;pp=st.paid;tp=st.term.charge
            pre=st.before(z,fresh=versions=='fresh');clean,z,energy,_,_=amp.step(pre,nr)
            gains[b].extend((20*np.log10(abs(np.sum(clean*local.conj(),axis=1)/np.sum(abs(local)**2,axis=1)))).tolist())
            cs=cost[b];cs['weight']+=st.paid-pp;cs['coldweight']+=st.cold-cp;cs['terminal']+=st.term.charge-tp;cs['amp']+=energy
        err+=np.sum(abs(z-target)**2);ref+=np.sum(abs(target)**2);errors.append(relative(z,target))
        if probe_profile=="cancel_one_output":
            zeros.extend(abs(z[np.arange(streams),indices]).tolist())
            zero_input_targets.extend(abs(target[np.arange(streams),indices]).tolist())
    rails=[]
    for entry in cost:
        factor=1000/(calls*n*n)
        rails.append(dict(weight=entry['weight']/.25*factor,cold_weight=entry['coldweight']/.25*factor,terminal=entry['terminal']/.25*factor,signal_amplifier=entry['amp']*factor))
    result=dict(n=n,k=k,l=l,tm=tm,db=db,brightness=br,slope=sl,eta=eta,route_db_cm=route,extinction_db=ext,per_gate_db=gate,seed=seed,profile=profile,input_profile=input_profile,
                saturation_pj=sat,gain_cap_db=cap,noise_figure_db=nf,per_W_gain_calibrated=calibrated,gain_margin_db=gain_margin_db,feedback_coupler=feedback_coupler,W_sequence=versions,actual_stage_rails_fj=rails,
                actual_each_stage_fj=[r['weight']+r['terminal']+r['signal_amplifier'] for r in rails],
                fresh_weight_counterfactual_each_stage=[r['cold_weight']+r['terminal']+r['signal_amplifier'] for r in rails],
                each_stage_heldout_gain_db_quantiles=[np.quantile(v,[0,.05,.5,.95,1]).tolist() for v in gains],
                fraction_columns_nonnegative_projected_gain=[np.mean(np.array(v)>=0) for v in gains],calibration_bias_db=bias,
                native_two_stage_weighted_rms=sqrt(err/ref),per_column_group_error=errors,calls=calls,independent_streams=streams,
                weak_input_fit_error=max(phs),calibration_optical_charges_excluded=True,source_teeth=l*(2*n-1),source_span_thz=((l-1)*stages[0].band_offset+2*n-2)*.025,installed_guides_per_MVM=k+1,
                physical_compute_visits=n//l,terminal_visits=tm*l,core_calendar=stages[0].cs,terminal_calendar=stages[0].ct)
    if probe_profile:
        result["heldout_probe_profile"]=probe_profile
    if profile in ('correlated','correlated_contractive','dense_contractive'):
        result["matrix_spectral_norms"]=np.linalg.norm(ws,ord=2,axis=(-2,-1)).tolist()
    if zeros:
        result["targeted_zero_field_rms"]=float(np.sqrt(np.mean(np.square(zeros))))
        result["targeted_zero_field_max"]=max(zeros)
        result["ideal_cancelled_field_max"]=max(zero_input_targets)
    return result
if __name__=='__main__':
    for n,k,l,tm,db,br in [(48,2,2,4,25,100000),(72,6,1,2,27,150000),(64,8,1,4,26,100000)]:
        for seed in [101,159,261126]:
            for sl,route,gate,nf,cal,prof,sat in [(4.,.03,.03,3.01,True,'dense',10.),(4.,.03,.03,3.01,False,'dense',10.),(4.,.1,.05,5.,True,'dense',3.),(1.,.03,.03,3.01,True,'dense',10.),(4.,.03,.03,3.01,True,'orthogonal',10.),(4.,.03,.03,3.01,True,'correlated',10.)]:
                print(json.dumps(case(n,k,l,tm,db,br,sl,.65,route,40.,gate,seed,prof,sat,db+3,nf,cal),allow_nan=False),flush=True)
