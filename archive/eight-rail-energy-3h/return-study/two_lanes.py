"""Two independent vectors traverse adjacent replicas of the eight-rail MVM.

Each replica has its own two native loops per guide and its own amplifiers.
A high-band packet can traverse both homologous DFG guides before returning to
the one fiber bank. The benchmark charges a matrix load for 96 total vectors.
"""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import replay
from independent_focus import workload
from ledger import Pricing, price_stage
from reconcile import reconcile
from wdm_link import NativeLeakage


def joint_meter(first, second):
    if first is None or second is None:
        if first is not second:
            raise ValueError("Input amplifier presence differs between lanes.")
        return None
    return {k:first[k]+second[k] for k in first}


def lane_source(first, second, key, shared):
    if len(first[key]) != len(second[key]):
        raise ValueError("Each complete batch requires one vector on each lane.")
    if shared:
        return first[key]
    return [a+b for a,b in zip(first[key],second[key])]


def main(config, link):
    independent_returns = link.get("independent_returns", False)
    temporal = link.get("temporal_proxy",False)
    if temporal and independent_returns:
        raise ValueError("The clustered proxy represents a locally reused pump.")
    adjust_phase = link.get("per_guide_phase_trim", False)
    loss_db = link["loss_db"]
    row_boost = link.get("second_row_boost_db", 0.)
    chip_seed_shift = link.get("chip_seed_shift", 0)
    if config["reads"] % 2 or config["calls"] % 2 or config["calls"] < 4:
        raise ValueError("Use 2 or more probe pairs and an even total vector residence.")
    cfg = dict(config)
    local_reads=config["reads"]//2
    # replay.run operates its diagnostic driver on the serialized two-lane
    # vectors. Each actual pump reservoir still sees one pass per pair.
    cfg["reads"] = max(local_reads,config["calls"])
    cfg["amplifier_reads"] = config.get("amplifier_reads",2048)//2
    if config["calls"] > config["reads"]:
        raise ValueError("The diagnostic pair count exceeds this matrix residence.")

    pairs = []
    scores = []
    original_array = replay.Array
    original_scores = replay.tile.wave.readout_energy

    class ArrayPair:
        def __init__(self, c, weights, seed, **opts):
            c=dict(c,reads=local_reads)
            records=opts["records"]
            # Both arrays belong to the same stage in a two-stage cascade.
            other_records = records.copy()
            self.first = original_array(c, weights, seed, **opts)
            c2=dict(c, gain_db=c["gain_db"]+row_boost, cap_db=c["cap_db"]+row_boost)
            settings=opts["settings"]
            walk_scale=link.get("second_walkoff_scale",1.)
            settings2=replace(settings, eta_sfg=settings.eta_sfg*link.get("second_eta_scale",1.),
                              ng_signal=settings.ng_pump+walk_scale*(settings.ng_signal-settings.ng_pump),
                              ng_partial=settings.ng_pump+walk_scale*(settings.ng_partial-settings.ng_pump),
                              phase_mismatch_rad_mm=settings.phase_mismatch_rad_mm+link.get("second_qpm_rad_mm",0.))
            self.second = original_array(c2, weights, seed+chip_seed_shift,
                                         **dict(opts,records=other_records,settings=settings2))
            self.live=~getattr(self.first,"inactive",np.zeros(self.first.sites,dtype=bool))
            # Coupled-field arrays are sqrt(energy * local coupling per pJ).
            # Crossing chips must conserve physical photons in both directions.
            self.field_units=math.sqrt(self.second.slope/self.first.slope)
            if not chip_seed_shift:
                # Matching static transfer functions still leaves two independent
                # vacuum inputs, phase references and amplifier noise channels.
                self.second.branch_rng = np.random.default_rng(seed+370021)
                self.second.input_rng = np.random.default_rng(seed+560171)
                self.second.gain_cell.rng_opa = np.random.default_rng(seed+710297)
                if self.second.front:
                    self.second.front.rng_opa = np.random.default_rng(seed+801091)
            self.step=0
            self.active=self.first
            self.previous_first=self.previous_second=self.external=None
            self.predicted_first=self.predicted_second=None
            self.to_second=None
            self.phase=None
            self.link_amplitude=self.field_units*10**(-loss_db/20)
            gdd=link.get("gdd_ps2",0.)
            self.spectral = np.exp(-.5j*gdd*self.first.weight_omega**2) if gdd else None
            self.link_rng=np.random.default_rng(seed+428911)
            static_rng=np.random.default_rng(seed+920441)
            self.as_fabricated_phase=(static_rng.uniform(-np.pi,np.pi,self.first.sites)
                                       if link.get("unregistered_static_phases",False)
                                       else np.zeros(self.first.sites))
            self.static_trim_residual=static_rng.normal(0.,link.get("residual_static_rms_rad",0.),self.first.sites)
            self.detail={}
            pairs.append((self.first.rec,self.second.rec,self.detail))
            self.trim=10**(self.first.settings.mask_db/20)
            self.first_passive_high=np.prod([np.broadcast_to(linear[2],self.first.ns)
                                             for linear in self.first.linear_steps],axis=0)
            self.flat_passive=np.allclose(self.first_passive_high,self.first_passive_high[0],rtol=1e-13,atol=1e-13)
            self.first_mix=self.first.one_mix
            self.first.one_mix=self.audit_first_mix
            self.native_link=None
            if link.get("native_selector_er_db") is not None:
                self.native_link=NativeLeakage(self.first,self.second,link,seed,independent_returns)
                self.second_mix=self.second.one_mix
                self.second.one_mix=self.mix_second

        def __getattr__(self, name):
            return getattr(self.active,name)

        def encode(self,x):
            # wave.run prepares the target and local reference before flow
            # advances to this lane. Keep its per-lane diagnostic synchronized.
            upcoming=self.first if self.step%2==0 else self.second
            return upcoming.encode(x)

        def audit_first_mix(self,s,i,p):
            if self.first._training:
                self.first_mix(s,i,p)
                if self.native_link:
                    self.native_link.give(s,i)
                return
            if self.flat_passive:
                linear=self.first_passive_high[0]*p
            else:
                linear=np.fft.ifft(np.fft.fft(p,axis=-1)*self.first_passive_high,axis=-1)
            self.first_mix(s,i,p)
            delta=p-linear
            self.high_error+=float(np.sum(abs(delta)**2))
            self.high_ref+=float(np.sum(abs(linear)**2))
            self.high_overlap+=np.vdot(linear,delta)
            if self.native_link:
                self.native_link.give(s,i)

        def mix_second(self,s,i,p):
            self.native_link.accept(s,i)
            self.second_mix(s,i,p)

        def characterize(self):
            # A scalar trimmer per link is permitted. It cannot repair a
            # different visit-dependent or frequency-dependent mask on copy B.
            norm1 = np.zeros(self.first.sites)
            norm2 = np.zeros_like(norm1)
            overlap = np.zeros_like(norm1,dtype=complex)
            for p,q in zip(self.first.pumps,self.second.pumps):
                q=q*self.trim
                norm1+=np.sum(abs(p)**2,axis=-1)
                norm2+=np.sum(abs(q)**2,axis=-1)
                overlap+=np.sum(p.conj()*q,axis=-1)
            calibrated_path=(np.zeros_like(self.as_fabricated_phase)
                             if link.get("register_static_path",False) else self.as_fabricated_phase)
            relative_phase=(np.angle(overlap) if adjust_phase else calibrated_path)
            phase=np.exp(1j*(relative_phase+self.static_trim_residual))
            self.phase=(phase*self.link_amplitude)[:,None]
            normalized=np.sqrt(norm1[self.live]*norm2[self.live])
            # A shape comparison removes only one scale per physical guide.
            self.detail.update(active_weight_routes=int(self.live.sum()),
                               ideal_mask_mean_coherent_overlap=float(np.mean(abs(overlap[self.live])/normalized)),
                               ideal_mask_min_coherent_overlap=float(np.min(abs(overlap[self.live])/normalized)),
                               ideal_mask_rms_phase_rad=float(np.sqrt(np.mean(np.angle(overlap[self.live])**2))),
                               ideal_mask_min_real_overlap_after_trim=float(np.min((np.conj(phase[self.live])*overlap[self.live]).real/normalized)),
                               relative_coupling_per_pj=float(self.field_units**2),
                               as_fabricated_link_phase_rms=float(np.sqrt(np.mean(self.as_fabricated_phase**2))),
                               link_actuator_rms_after_registration=float(np.sqrt(np.mean(self.static_trim_residual**2))))
            if link.get("joint_compile",False):
                if independent_returns:
                    raise ValueError("A common two-device mask requires one shared return.")
                # A single external weight writer can use static calibrations
                # of both devices. Pull B's compiled mask back to A on the
                # same 267 pump teeth, then average at A. Exclude unknown
                # residual phase, random timing and actual future input data.
                a=self.first
                grid=np.arange(a.FS)*(a.ns//a.FS)
                transfer=self.first_passive_high[grid]
                if self.spectral is not None:
                    transfer=transfer*self.spectral[grid]
                transfer=transfer[None,:]*self.link_amplitude*np.exp(1j*relative_phase)[:,None]
                support=a.pump_u%a.FS
                na=nb=da=db=after=0.
                for pa,pb in zip(self.first.pumps,self.second.pumps):
                    original=np.fft.fft(pa[:,a.sl],axis=-1)[:,support]
                    wanted=np.fft.fft(pb[:,a.sl]*self.trim,axis=-1)[:,support]
                    route=transfer[:,support]
                    mixed=.5*(original+wanted/route)
                    na+=float(np.vdot(original,original).real)
                    nb+=float(np.vdot(wanted,wanted).real)
                    da+=float(np.vdot(mixed-original,mixed-original).real)
                    db+=float(np.vdot(route*mixed-wanted,route*mixed-wanted).real)
                    after+=float(np.vdot(mixed,mixed).real)
                    modes=np.zeros((a.sites,a.FS),complex)
                    modes[:,support]=mixed
                    pa[:,a.sl]=np.fft.ifft(modes,axis=-1)
                self.detail["joint_program"]=dict(rms_command_change_A=math.sqrt(da/na),
                    rms_predicted_command_error_B=math.sqrt(db/nb),relative_incident_weight_power_A=after/na,
                    independent_matrix_programs_loaded=1)
            if independent_returns:
                for target in self.second.pumps:
                    target *= self.trim
            else:
                # Retain no second matrix program in the shared hardware.
                self.second.pumps=[]

        def linked(self, output, training=False):
            result=[]
            for pulse in output:
                if pulse.ndim==3:
                    pulse=pulse[0]
                response = self.spectral
                clock_fs = link.get("residual_timing_rms_fs",0.)
                phase_rms = link.get("residual_carrier_phase_rms",0.)
                if clock_fs and not training:
                    shift_ps = self.link_rng.normal(0,clock_fs*.001,(self.first.sites,1))
                    timing = np.exp(-1j*shift_ps*self.first.weight_omega)
                    response = timing if response is None else timing*response
                if response is not None:
                    pulse=np.fft.ifft(np.fft.fft(pulse,axis=-1)*response,axis=-1)
                if phase_rms and not training:
                    pulse = pulse*np.exp(1j*self.link_rng.normal(0,phase_rms,(self.first.sites,1)))
                result.append(pulse*self.phase)
            return result

        def lock_external_return(self, predicted):
            if independent_returns:
                self.first.lock_external_return(self.predicted_first)
                self.second.lock_external_return(self.predicted_second)
                self.detail["optimal_external_feedback"]=[self.coupler_optimum(self.first,self.predicted_first),
                                                         self.coupler_optimum(self.second,self.predicted_second)]
            else:
                self.first.lock_external_return(self.predicted_second)
                self.detail["optimal_external_feedback"]=[self.coupler_optimum(self.first,self.predicted_second)]

        def coupler_optimum(self,sim,returned):
            direct=back=cross=0.
            transmission=10**(-sim.c["return_db"]/20)
            for target,pulse in zip(sim.pumps,returned):
                physical=np.fft.ifft(np.fft.fft(pulse,axis=-1)*sim.static_fiber_h,axis=-1)*transmission
                if sim.c.get("clip_topup_to_window",False):
                    physical=physical*sim.pumpwin
                    target=target*sim.pumpwin
                direct+=float(np.vdot(target,target).real)
                back+=float(np.vdot(physical,physical).real)
                cross+=float(np.vdot(target,physical).real)
            hot=(local_reads-1)/local_reads
            tot=direct+hot*back
            coh=max(0.,hot*cross)
            best=2*coh/(tot+math.sqrt(max(0.,tot**2-4*coh**2)))
            chosen=sim.c["u_ret"]
            def cost(u):
                return (direct-2*coh*u+hot*back*u*u)/((1-u*u)*sim.FS*sim.slope)
            return dict(chosen_amplitude=chosen,optimal_amplitude=best,
                        chosen_source_optical_pj=cost(chosen),
                        optimum_source_optical_pj=cost(best))

        def return_to_first_units(self,pulses):
            if self.field_units == 1:
                return pulses
            return [p/self.field_units for p in pulses]

        def flow(self,x,ret,mean,rng,training=False):
            if training:
                self.characterize()
                if self.native_link:
                    self.native_link.start()
                y,p,st = self.first.flow(x,None,None,rng,True)
                self.predicted_first=p if independent_returns else None
                if not independent_returns:
                    self.second.pumps=self.linked(p,True)
                # A second calibration field on copy B has different inputs on
                # each rail. Neither live lane knows the other lane's future x.
                _,self.predicted_second,_=self.second.flow(np.roll(x,1,axis=1),None,None,rng,True)
                if self.native_link:
                    self.native_link.finish()
                if not independent_returns:
                    self.predicted_second=self.return_to_first_units(self.predicted_second)
                    self.second.pumps=[]
                return y,None,st
            if self.step%2 == 0:
                self.active=self.first
                self.high_error=self.high_ref=0.
                self.high_overlap=0j
                if self.native_link:
                    self.native_link.start()
                previous=self.previous_first if independent_returns else self.external
                predicted=self.predicted_first if independent_returns else self.predicted_second
                y,p,st=self.first.flow(x,previous,predicted,rng)
                correction=self.high_overlap/self.high_ref
                self.detail.setdefault("first_DFG_residual_vs_passive",[]).append(dict(
                    fractional_rms=math.sqrt(self.high_error/self.high_ref),
                    best_complex_scalar_real=float(1+correction.real),
                    best_complex_scalar_imag=float(correction.imag),
                    remaining_rms_after_scalar=math.sqrt(max(0.,self.high_error/self.high_ref-abs(correction)**2))))
                if independent_returns:
                    self.previous_first=p
                else:
                    self.to_second=self.linked(p)
            else:
                self.active=self.second
                if independent_returns:
                    y,self.previous_second,st=self.second.flow(x,self.previous_second,self.predicted_second,rng)
                else:
                    self.second.pumps=self.to_second
                    y,self.external,st=self.second.flow(x,None,None,rng)
                    self.external=self.return_to_first_units(self.external)
                    self.second.pumps=[]
                    self.to_second=None
                if self.native_link:
                    self.native_link.finish()
            self.step+=1
            return y,None,st

    def split_scores(samples,reads,fresh):
        values=np.asarray(samples)
        by_lane=[]
        for index in (0,1):
            a=values[index::2]
            by_lane.append(dict(vectors=len(a),field_rms=float(np.sqrt(a[:,0].sum()/a[:,1].sum())),
                                minimum_local_gain_db=float(a[:,2].min()),
                                vector_rms=np.sqrt(a[:,0]/a[:,1]).tolist()))
        scores.append(by_lane)
        return original_scores(samples,reads,fresh)

    panel=link.get("workload","dense")
    if panel=="independent-focus" and cfg["challenge"]!="dense":
        raise ValueError("The independent concentrated panel needs both physical matrices supplied by the panel.")
    with patch.object(replay,"Array",ArrayPair), patch.object(replay.tile.wave,"readout_energy",split_scores), \
         workload(replay.tile.wave,panel):
        result=replay.run(cfg)

    for index,(first,second,detail) in enumerate(pairs):
        stage=result["stages"][index]
        shared=not independent_returns
        meter=dict(first)
        meter.update(weight_source_optical_pj=lane_source(first,second,"weight_source_optical_pj",shared),
                     weight_direct_optical_pj=first["weight_direct_optical_pj"]+
                     (0 if shared else second["weight_direct_optical_pj"]),
                     rf_line_pj=2*first["rf_line_pj"], rf_driver_channels=2*first["rf_driver_channels"],
                     macs=2*1024**2,
                     native_signal_optical_pj=first["native_signal_optical_pj"]+float(np.mean(second["signal_optical_pj"])),
                     row=joint_meter(first["row"],second["row"]),
                     input=joint_meter(first["input"],second["input"]))
        if temporal:
            meter.update(issue_ns=2*first["issue_ns"],rf_driver_channels=first["rf_driver_channels"])
        if not independent_returns:
            meter["rf_bias_mw"]=meter.get("rf_bias_mw",0.)+detail["active_weight_routes"]*link.get("trim_hold_mw_per_site",0.)
        keep=("row_cold_peak_pump_w","input_cold_peak_pump_w","max_guide_pump_w_by_vector",
              "weight_incident_optical_pj","weight_exit_optical_pj","before_and_after_PSA","spectral_partition")
        stage["lane_meters"]=[{k:rec[k] for k in keep if k in rec} for rec in (first,second)]
        stage["lane_scores"]=scores[index]
        stage["mask_match"]=detail
        stage["batch_meter"]=meter
        stage.pop("raw_meter")
        stage["ledger"]=price_stage(meter,weights_reads=local_reads,amplifier_reads=cfg["amplifier_reads"],
                                    pricing=Pricing.for_config(cfg))
        stage["fj_mac"]=stage["ledger"]["total_fj_mac"]
    result["pair"]=link
    result["temporal_proxy"]=temporal
    result["settings"]["reads"]=local_reads
    result["two_vectors_per_issue"]=True
    if temporal:
        result["issue_ns"]*=2
    else:
        result["rate_TOPS"]*=2
        result["number_of_matrix_guides"]*=2
    result["external_weight_banks"]=pairs[0][2]["active_weight_routes"]*(2 if independent_returns else 1)
    result["global_vectors_per_weight_load"]=config["reads"]
    result["probe_pairs_per_stage"]=cfg["calls"]//2
    result["scope"]="Two protected noisy arrays per physical stage and an independent matrix in the next stage."
    if cfg["challenge"]=="focus":
        result["scope"]="Adversarial repeated vector focused by a Householder matrix and undone by the same reflection."
    elif panel=="independent-focus":
        result["scope"]="Two independent signed/permuted dense orthogonal matrices, independent inputs giving one bright output rail per vector."
    if temporal:
        result["scope"]="Two-slot waveform approximation on one physical array, separate native states and OPA pulses; exchange-switch drive and finite isolation are external in bounds.json."
    return reconcile(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    link=config.pop("two_lanes")
    start=time.monotonic()
    try:
        result=main(config,link)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exception:
        result=dict(status="rejected",reason=str(exception),config=config,two_lanes=link)
    result["elapsed_seconds"]=time.monotonic()-start
    args.out.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    print(args.out,result["status"],
          [(round(s["fj_mac"],2),[round(v["field_rms"],3) for v in s["lane_scores"]]) for s in result.get("stages",[])],flush=True)
