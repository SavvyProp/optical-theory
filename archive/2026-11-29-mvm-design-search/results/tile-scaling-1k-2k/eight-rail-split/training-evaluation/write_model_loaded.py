"""Post-write differential reads with one restored F132 tile in the archived 3T solver.

Positive rank-one field increments are added directly to stored guide pumps.
A separate software-compiled oracle checks the finite read engine itself.
"""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from write_model import F, N, V, native_encoder

HERE = Path(__file__).resolve().parent
WIDE = HERE.parents[1] / "wide" / "wave.py"
spec = importlib.util.spec_from_file_location("archive_wave", WIDE)
wave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave)


def isolated_tile():
    """Get exactly the settings wave.run builds, including finite RF loss."""
    options = json.loads((HERE.parent / "rf9-L2-unity.json").read_text())["options"]
    options.update(n=N, rails=1, seed=140915)
    fixture = []
    class FixtureReady(Exception):
        pass
    def capture(c, w, device, *, o, ch):
        fixture.append((c.copy(), device, o))
        raise FixtureReady()
    with patch.object(wave, "RestoredBank", capture):
        try:
            wave.run(SimpleNamespace(**options))
        except FixtureReady:
            pass
    c, device, opa = fixture[0]
    cap = wave.pair_code(F, "flat")
    native = native_encoder()
    basis = (cap.conj().T @ native).real
    assert np.max(abs(cap @ basis - native)) < 1e-13
    def compile_weights(W):
        sim = wave.RestoredBank(c, basis@W@basis.T, device, o=opa, ch=None)
        sim.pumps *= 10**(options["mask_db"]/20)
        return sim
    return c, device, options, native, basis, compile_weights


def sfg_program(native_outer, response):
    """Two 66-slot pump spectra. For rank one this is the weak SFG convolution."""
    q = np.arange(2*F-1)[:,None]
    m = np.arange(V)[:,None]
    out = np.zeros((V,2,2*F-1),complex)
    for p in range(2):
        j = np.arange(p,F,2)
        k = q-j
        valid = (k>=0)&(k<F)
        pairs = np.where(valid, native_outer[k.clip(0,F-1),j]*response[k.clip(0,F-1),j], 0.)
        out[:,p] = (np.fft.fft(pairs,axis=1).T/V)*np.exp(-2j*np.pi*m*p/F)
    return out


def spectra(sim):
    return np.fft.fft(sim.pumps[:,:,sim.sl],axis=-1)[:,:,:2*F-1]/sim.FS


def physical_increment(sim, spectrum):
    inc = np.zeros_like(sim.pumps)
    inc[:,:,sim.sl] = np.fft.ifft(spectrum, n=sim.FS,axis=-1)*sim.FS
    return inc


def score(received, expected):
    dot = float(np.vdot(received,expected).real)
    return dict(rms_error=float(np.linalg.norm(received-expected)/np.linalg.norm(expected)),
                projected_gain=dot/float(np.vdot(expected,expected).real),
                cosine=dot/float(np.linalg.norm(received)*np.linalg.norm(expected)))


def writer_calibration(c, u, compile_weights, *, calibration_count=20):
    """Return (response_by_variant, fixed_gain_by_method) in archive pump units."""
    zero = compile_weights(np.zeros((N,N)))
    background = spectra(zero)
    # Use the same physical walk as this scalar forward fixture. The native
    # masks have no additional idealized material slew in this comparison.
    detuning = (np.arange(F)-(F-1)/2)*c["pitch"]/1000
    aperture = np.sinc(detuning[:,None]*(c["walk_ps"]-c["idler_walk_ps"])+
                       detuning[None,:]*c["walk_ps"])
    # The archived interleaver uses a nonzero fixed aperture-centering delay
    # in addition to the per-visit ramp. Include the opposite phase on saved X
    # as a practical fixed registration; upstream g conditioning is optional.
    fixed_delay = np.exp(-2j*np.pi*zero.uclock*np.arange(F))
    variations = {
        "nominal": aperture,
        "registered": aperture*fixed_delay[None,:],
        "registered_filter": aperture*fixed_delay[None,:]/zero.out_native_h[:,None],
    }
    powers = {name:np.zeros_like(background.real) for name in variations}
    corr = {name:np.zeros_like(background) for name in variations}
    rng = np.random.default_rng(67149)
    for _ in range(calibration_count):
        W = rng.normal(size=(N,N))/np.sqrt(N)
        encoded = u @ W @ u.T
        target = spectra(compile_weights(W)) - background
        for variant,response in variations.items():
            native = sfg_program(encoded,response)
            corr[variant] += native.conj()*target
            powers[variant] += abs(native)**2
    gains = {}
    for variant in variations:
        corr_v, power = corr[variant], powers[variant]
        gains[variant+"_scalar"] = np.sum(corr_v,axis=(0,2),keepdims=True)/np.sum(power,axis=(0,2),keepdims=True)
        gains[variant+"_tooth_slot"] = np.divide(corr_v,power,out=np.zeros_like(corr_v),where=power>1e-17*power.max())
    return variations, gains


def run():
    c, device, options, u, basis, compile_weights = isolated_tile()
    calibration_count = 20
    variations, gains = writer_calibration(c, u, compile_weights, calibration_count=calibration_count)
    output = {method:[] for method in ("recompiled_oracle",*gains)}
    residual=[];baseline=[];field_baseline=[]
    seeds=[17631,26147,38401,48397]
    step=.2
    for seed in seeds:
        rng=np.random.default_rng(seed)
        W=rng.normal(size=(N,N))/np.sqrt(N)
        g,x=rng.normal(size=(2,N))
        g/=np.linalg.norm(g);x/=np.linalg.norm(x)
        gradient=np.outer(g,x)
        probes=rng.normal(size=(13,N))
        probes[0]=x*np.sqrt(N)
        probes[1:]/=np.sqrt(np.mean(probes[1:]**2,axis=1,keepdims=True))
        sim=compile_weights(W)
        fields=sim.encode(probes@basis.T)
        frozen=sim.pumps.copy()
        def read(pumps):
            sim.pumps = pumps
            # training=True disables random matrix-guide drive jitter/vacuum
            # and previous input residue; nonlinear guide propagation remains.
            raw,_,_ = sim.flow(fields,None,None,np.random.default_rng(321),training=True)
            _,clean,*_ = sim.amplifier(raw,None,np.random.default_rng(947))
            return (sim.decode(clean)@basis).real, clean
        actual_ref, actual_wave=read(frozen)
        native_ref = sim.encode((probes@W.T)@basis.T)
        baseline.append(score(actual_ref,probes@W.T))
        field_baseline.append(float(np.linalg.norm(actual_wave-native_ref)/np.linalg.norm(native_ref)))
        explicit={variant:sfg_program(np.outer(u@g,u@x),response) for variant,response in variations.items()}
        # Verify the rank-one synthesis independently through zero-padded
        # sum-frequency convolution for slot 17 in each parity.
        for r in range(2):
            j=np.arange(r,F,2)
            xspec=np.zeros(F,complex);xspec[j]=(u@x)[j]*np.exp(-2j*np.pi*17*j/F)
            ideal=sfg_program(np.outer(u@g,u@x),np.ones((F,F)))
            assert np.max(abs(np.convolve(u@g,xspec)/V-ideal[17,r]))<1e-12
        plus_oracle=compile_weights(W+step*gradient).pumps
        minus_oracle=compile_weights(W-step*gradient).pumps
        oracle_inc=(plus_oracle-minus_oracle)/(2*step)
        target=probes@gradient.T
        residuals={}
        for method in output:
            if method=="recompiled_oracle":
                plus,minus=plus_oracle,minus_oracle
            else:
                variant=method.removesuffix("_scalar").removesuffix("_tooth_slot")
                inc=physical_increment(sim,explicit[variant]*gains[method])
                residuals[method]=float(np.linalg.norm(inc-oracle_inc)/np.linalg.norm(oracle_inc))
                plus,minus=frozen+step*inc,frozen-step*inc
            a,_=read(plus)
            b,_=read(minus)
            derivative=(a-b)/(2*step)
            output[method].append((derivative,target))
        residual.append(residuals)
    summary={}
    for method,entries in output.items():
        pred,goal=[np.asarray(m) for m in zip(*entries)]
        summary[method]=dict(same_key=score(pred[:,0],goal[:,0]),independent=score(pred[:,1:],goal[:,1:]))
    return dict(logical_width=N, physical_teeth=F, rails=1,
                matrix_guides=2, restoration_guides=1, physical_slots=V,
                rf_length_mm=options["rf_mm"], clock_ps=c["clock_ps"], simulator_samples_per_word=c["fs"],
                brightness=options["bright"], assumed_scalar_slope=options["slope"],
                pump_walk_ps=c["walk_ps"],idler_walk_ps=c["idler_walk_ps"],
                gain_db=options["gain"],passive_native_lap_db=c["lap_db"],device_seed=device,
                reference="rf9-L2-unity.json with n=128, rails=1, fixed seed 140915",
                seeds=seeds,step_norm=step,calibration_matrices=calibration_count,
                same_key_vectors=len(seeds),independent_probes=12*len(seeds),results=summary,
                cold_pump_program_relative_errors=residual, baseline_coordinate_forward=baseline,
                baseline_three_period_forward_rms=field_baseline,
                fixed_input_registration_ps=sim.uclock*1000/c["pitch"],
                scalar_gain_magnitudes_by_parity=np.abs(gains["nominal_scalar"]).ravel().tolist(),
                toothslot_gain_max=float(np.abs(gains["nominal_tooth_slot"]).max()),
                assumptions=[
                    "One independent 128x128 operator, 2:1 output coupler and its own pumped 9 mm OPA, not a block measured under the 16-input array sum. One fixed hardware instance; unchanged archive optical calibration, cold regenerated input pumps and unit logical RMS probe amplitude.",
                    "The 3T finite-window forward model includes deterministic manufacturing variation, loaded three-wave mixing, nonlinear output restoration, filter and gates. Same random seed and clean amplified output for both signs, no multi-cycle fiber retention or independent measurement-noise floor.",
                    "The applied SFG writes use the weak synchronized periodic pair transfer and midpoint group matching of this scalar fixture. Raw 263 generated teeth land in the existing pump words, four guard teeth start at zero. Model omits absolute write power and write path noise.",
                    "Calibration regresses target compiler coefficients on ideal SFG coefficients using 20 independent normalized dense matrices (superpositions of rank-one writes). Separate gains per guide, or per guide × tooth × slot. Holdout writes never use their own recompilation except for oracle and diagnostic comparison.",
                    "Registered cases add the fixed interleaver clock centering phase on saved X. The registered_filter case also prepares G with the inverse complex native read-filter response. All trims are independent of the test writes.",
                    "Central difference on independently compiled W±0.2gx^T tests a software oracle. The other two methods update frozen W pump fields using the physical SFG coefficients. Each case uses the same clean differential DFG readback.",
                ])


if __name__ == "__main__":
    results = run()
    HERE.joinpath("write_model_loaded.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps(results["results"],indent=2))
