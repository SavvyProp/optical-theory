"""Single retained input parity, eight-port row star, and existing degenerate PSA."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
sys.path.insert(0,str(HERE.parent))
import replay
from pricing_bridge import reprice_document
from rf_schedule import _device_pulse, _groups, _release_pulse, WORD_PS, grouped_deskew, separate_return_drive
sys.path.insert(0,str(HERE.parents[1]/"qualification/passive-gvd"))
from regularized import exterior_fractions


def priced_rf(full,cfg):
    # Price group-size remainders exactly, including 64 guides that can have a
    # different terminal grouping from 128. Both external 8-rail banks remain.
    base=separate_return_drive(full,cfg["rf_mm"],cfg["rf_group"])
    count=_groups(64,cfg["rf_group"])
    length=cfg["rf_mm"]
    group=cfg["rf_group"]
    signal=clear=release=0.
    for k,n in count.items():
        signal+=n*_device_pulse(length,group,k,base["signal_window_ps"])["wall_pj"]
        clear+=n*_device_pulse(length,group,k,WORD_PS)["wall_pj"]
        release+=n*_release_pulse(length,group,k,base["partial_release_window_ps"])["wall_pj"]
    banks=dict(base["line_pj_by_bank"],signal=2*signal*.65,partial=(clear+release)*.65)
    drive=dict(base,pulse_schedule="single-parity-64-guides-separate-native",
                rf_line_pj=sum(banks.values()),line_pj_by_bank=banks,
                rf_driver_channels=2*sum(count.values())+2*sum(_groups(8,group).values()),
                rf_terminations=2*sum(count.values())+2*sum(_groups(8,group).values()),
                driver_wall_pj_vector=sum(banks.values())/.65,
                actuated_matrix_guides=64,physical_fast_electrodes=144,switched_electrode_windows_per_vector=272,
                wall_pj_vector_at_reference_rf_efficiency=sum(banks.values())/.65)
    drive.update(grouped_deskew(64,length,group))
    return drive


def run(config,boost,seed,pairs,nodes,challenge,calibration,fit_steps=None,fit_reg=None,balanced=False,mask_ridge=0.,lane_pair=None):
    cfg=dict(config,seed=seed,calls=pairs,guide_slices=nodes,integrator="gauss",challenge=challenge)
    orig=replay.Array
    class SingleParity(orig):
        def __init__(self,c,w,device,**opts):
            self.balanced_parity=balanced
            sharp=dict(c,gain_db=c["gain_db"]+boost,cap_db=c["cap_db"]+boost)
            sharp["projection_mask_ridge"]=mask_ridge
            if fit_steps is not None:
                sharp["fit_steps"]=fit_steps
            if fit_reg is not None:
                sharp["fit_reg"]=fit_reg
            # With an eight-port terminal star, the Hermitian projection of
            # the retained branch receives 1/sqrt(2) of the full calibrated
            # field. The archived compiler also knows the new row gain.
            super().__init__(sharp,w if calibration=="projected" else math.sqrt(2)*w,device,**opts)
            if (self.sites,self.L,self.g,self.f)!=(128,2,2,132) or self.contra:
                raise ValueError("Single-parity reduction expects the stationary 8 rail, 2 parity guide geometry.")
            parity=np.indices((self.h,self.h)).sum(axis=0)%2 if balanced else np.zeros((self.h,self.h),int)
            self.connected=(np.arange(2)==parity[:,:,None])
            self.inactive=~self.connected.ravel()
            for pulse in self.pumps:
                pulse[self.inactive,:]=0.
            if calibration=="drop":
                self.star_phase[:,1::2]=0.
                self.star_phase[:,::2]*=math.sqrt(2)
            peak=max(float(np.max(abs(pulse))) for pulse in self.pumps)
            self.rec.update(peak_compiled_pump_field_before_trim=peak,
                            programmed_matrix_cold_peak_pump_w=(peak*10**(self.settings.mask_db/20))**2/
                            (self.slope*(1000/self.c["pitch"])),before_and_after_PSA=[],
                            field_calibration_iterations=self.c["fit_steps"],
                            field_calibration_regularization=self.c["fit_reg"],
                            mask_inverse_relative_ridge=mask_ridge,
                            field_calibration_transfer=("material-2d" if calibration=="projected" else "original"),
                            spectral_partition={"before_row":[],"delivered":[]},
                            average_finite_gate_mask_residual=float(np.mean(self.fit_history)))
            self.quadrature_reference=np.exp(-2j*np.pi*(self.f-1)/2*self.u)

        def ingress(self,native):
            if not balanced:
                return super().ingress(native)
            if self._training:
                signal=super().ingress(native)*math.sqrt(2)
                signal[:,self.inactive,:]=0.
                return signal
            # Each physical AWGR port sees a separate 1:4 fanout. Put the
            # single incident port field into its uniform supermode and draw
            # three independent vacuum supermodes for its unused inputs.
            vac=lambda shape: replay.half_vacuum(self.branch_rng,shape,self.FS,self.bright)
            edge=self.c["edge_ps"]*self.c["pitch"]/1000
            a=replay.rotation(self.u,edge)
            unused=vac(native.shape)
            duplicated=(np.roll(native+unused,-self.FS,axis=-1)*np.cos(a)+(native-unused)*np.sin(a))/math.sqrt(2)
            unused=vac(native.shape)
            paths=np.stack([(duplicated+unused)/math.sqrt(2),np.roll((duplicated-unused)/math.sqrt(2),self.FS//2,axis=-1)],axis=2)
            dft=np.array([[1,1],[1,-1]])/math.sqrt(2)
            grouped=np.einsum("haj,vhjt->vhat",self.mix@dft,paths,optimize=True)
            grouped=np.roll(grouped,round(self.uclock*self.FS),axis=-1)
            v,h,g,ns=grouped.shape
            active=self.connected[None,:,:,:,None]
            unused=vac((v,h,h,g,ns))
            common=np.sum(active*unused,axis=1,keepdims=True)/4
            fan=active*(grouped[:,None,:]/2+unused-common)
            capture=np.sin(replay.rotation(self.u+self.span_delay,edge))*np.cos(replay.rotation(self.u-1,edge))
            transfer=capture*self.port
            return self.norm*(fan.reshape(v,self.sites,ns)*transfer+vac((v,self.sites,ns))*replay.complementary(transfer))

        def one_mix(self,s,i,p):
            # Virtual arrays for discarded ports keep the archived, exact
            # even-port AWGR/fanout noise covariance. They have no material
            # interaction, stored pump, or contribution to the terminal star.
            s[:,self.inactive,:]=0.
            i[:,self.inactive,:]=0.
            p[:,self.inactive,:]=0.
            super().one_mix(s,i,p)

        def amplifier(self,raw,state,rng):
            out=super().amplifier(raw,state,rng)
            for plane,field in (("before_row",raw),("delivered",out[0])):
                self.rec["spectral_partition"][plane].append(exterior_fractions(field,self.sl,self.grid))
            def fraction(x):
                ref=x*self.quadrature_reference
                return float(np.linalg.norm(ref.imag)/max(1e-30,np.linalg.norm(ref)))
            target=self.last_target
            clean=out[1]
            scalar=np.vdot(target,clean)/np.vdot(target,target)
            denom=np.linalg.norm(target)
            self.rec["before_and_after_PSA"].append(dict(
                input_orthogonal_field_fraction=fraction(raw),output_orthogonal_field_fraction=fraction(out[0]),
                clean_local_gain_db=float(20*np.log10(abs(scalar))),
                aligned_clean_local_target_rms=float(np.linalg.norm(clean-scalar*target)/denom),
                output_minus_deterministic_row_rms=float(np.linalg.norm(out[0]-clean)/denom)))
            return out

    if calibration=="projected":
        from calibration import compile_half
        compiler=patch.object(replay,"material_compiler",lambda: compile_half)
    else:
        compiler=nullcontext()
    with patch.object(replay,"Array",SingleParity), compiler:
        if lane_pair is None:
            r=replay.run(cfg)
        else:
            from two_lanes import main as run_pair
            r=run_pair(cfg,lane_pair)
    full=r["rf_driver"]
    driver=priced_rf(full,cfg)
    copies=1 if lane_pair is None else 2
    if calibration=="drop":
        for stage in r["stages"]:
            stage["two_parity_compiler_weak_error_before_selection"]=stage.pop("weak_max_compiler_residual")
    r.update(number_of_matrix_guides=64*copies,readout_star_ports=8,single_parity=True,balanced_parity=balanced,
             input_fanout_outputs_per_parity=4 if balanced else 8,row_boost_db=boost,
             physical_row_setpoint_db=cfg["row_db"]+boost,mask_calibration=calibration,rf_driver=driver,rf_schedule=driver["pulse_schedule"],
             reference_two_parity_rf=full,
             scope="Same 8 Hermitian ports at both stages; one parity per tile; eight-port row star; surviving nonlinear fields and row PSA replayed. SFG writes and reverse transfer unvalidated.")
    if lane_pair is not None:
        r["scope"]+=" Two separate arrays process independent vectors of the same W; a distinct W consumes both emitted native fields."
        r["high_band_interlane_guides"]=0 if lane_pair["independent_returns"] else 64
        if lane_pair.get("calibration_dwell_ns_per_weight"):
            burst=r["issue_ns"]*r["settings"]["reads"]
            dwell=lane_pair["calibration_dwell_ns_per_weight"]
            r["matrix_calibration"]=dict(active_burst_ns=burst,calibration_ns=dwell,
                supply_mw_per_site=lane_pair["calibration_supply_mw_per_site"],
                paid_pj_per_load=cfg["pricing"]["cold_weight_program_pj"],
                issue_duty=burst/(burst+dwell),sustained_rate_TOPS=r["rate_TOPS"]*burst/(burst+dwell))
    return reprice_document(r)


if __name__=="__main__":
    app=argparse.ArgumentParser(description=__doc__)
    app.add_argument("--config",type=Path,required=True)
    app.add_argument("--out",type=Path,required=True)
    app.add_argument("--row-boost-db",type=float,default=10*math.log10(2))
    app.add_argument("--seed",type=int,default=291113)
    app.add_argument("--calls",type=int,default=4)
    app.add_argument("--nodes",type=int,default=6)
    app.add_argument("--challenge",choices=("dense","focus"),default="dense")
    app.add_argument("--calibration",choices=("drop","projected"),default="projected")
    app.add_argument("--fit-steps",type=int,default=None)
    app.add_argument("--fit-reg",type=float,default=None)
    app.add_argument("--balanced",action="store_true",help="Connect each AWGR parity port to four output rails.")
    app.add_argument("--mask-ridge",type=float,default=0,help="Use the physical exterior filter response and this relative Tikhonov factor.")
    app.add_argument("--lane-pair",type=Path,help="Physical serial pump handoff JSON. --calls is total vectors in both lanes.")
    a=app.parse_args()
    if (a.fit_steps is not None and a.fit_steps<0) or (a.fit_reg is not None and a.fit_reg<0) or a.mask_ridge<0:
        app.error("Calibration iterations and regularization must be nonnegative.")
    if a.balanced and a.calibration=="drop":
        app.error("Balanced parity needs the real-linear projected calibration.")
    cfg=json.loads(a.config.read_text())
    cfg.pop("two_lanes",None)
    start=time.monotonic()
    link=json.loads(a.lane_pair.read_text()) if a.lane_pair else None
    if link is not None and (not a.balanced or link.get("temporal_proxy")):
        app.error("The paired 64-guide validation uses two physically separate balanced arrays.")
    r=run(cfg,a.row_boost_db,a.seed,a.calls,a.nodes,a.challenge,a.calibration,a.fit_steps,a.fit_reg,a.balanced,a.mask_ridge,link)
    r["elapsed_seconds"]=time.monotonic()-start
    a.out.write_text(json.dumps(r,indent=1,allow_nan=False)+"\n")
    print(a.out,[(round(s["fj_mac"],2),round(s["whole_record_rms"],4),round(s["min_local_gain_db"],3)) for s in r["stages"]])
