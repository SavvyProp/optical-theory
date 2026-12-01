"""Weak SFG write and reciprocal DFG read of one 132-tooth, two-parity tile.

Apply delta(g, x) to obtain the additive logical update for +g x^T. Timing
references are at the guide midpoint. Read and write use the same material
aperture. The scalar, tooth and dispersive trims are determined from the static
kernel, independent of examples. Run with OPENBLAS_NUM_THREADS=1.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CARD = HERE.parent / "material" / "material-F132-p24-t200-peak.json"
F, V, N = 132, 66, 128


def native_encoder():
    # edge_code.native_basis's raised-cosine-4 has zero spectral roll here:
    # d + guard = F, so its explicit rectangular-spectrum construction applies.
    centered = np.arange(F) - (F - 1) / 2
    centers = (np.arange(N) + 2.5) / F
    return np.exp(-2j * np.pi * np.outer(centered, centers)) / np.sqrt(F)


def coupon_fields():
    card = json.loads(CARD.read_text())
    d = card["card"]["coupon"]
    if d["segments"] != 1:
        raise ValueError("This transfer assumes a uniform, unsegmented guide.")
    frequency = (np.arange(F) - (F - 1)/2) * card["pitch"] / 1000
    offset_s = (d["ng_high"] - d["ng_signal"]) * d["length_mm"] / .299792458
    offset_i = (d["ng_high"] - d["ng_idler"]) * d["length_mm"] / .299792458
    # j labels the signal column and k the error/partial-result row.
    aperture = np.sinc(offset_i * frequency[:, None] + offset_s * frequency[None, :])
    ret = card["return"]
    sample = np.array(ret["native_detuning_THz"])
    phase = []
    for values, gdd in zip(ret["low_mode_group_phase_samples_rad"],
                           (ret["signal_gdd_ps2"], ret["idler_gdd_ps2"])):
        # Same local phase fit as joint_coupon_search.higher_coeff.
        residual = np.array(values) - .5*gdd*(2*np.pi*sample)**2
        coeff = np.linalg.lstsq(np.stack([sample**n for n in range(3, 7)], axis=1),
                                residual, rcond=None)[0]
        phase.append(.5*gdd*(2*np.pi*frequency)**2 +
                     np.stack([frequency**n for n in range(3, 7)], axis=1) @ coeff)
    return aperture, phase


class SFGWriter:
    """Effective additive logical operator. g and x are real 128-vectors."""
    def __init__(self, mode="scalar", residual_fraction=1., *, fields=None):
        self.mode = mode
        self.u = native_encoder()
        self.decode = self.u.conj().T.copy()
        self.aperture, phase = coupon_fields() if fields is None else fields
        self.return_phase = [residual_fraction * p for p in phase]
        self.transfer = self.aperture**2
        self.gains = []
        j = np.arange(F)[None, :]
        self.q = np.arange(F)[:, None] + j
        if mode == "ideal":
            self.transfer = np.ones((F, F))
        elif mode in ("scalar", "tooth"):
            for parity in range(2):
                t = self.transfer[:, parity::2]
                if mode == "scalar":
                    gain = t.sum() / np.square(t).sum()
                else:
                    q = self.q[:, parity::2]
                    sums = np.bincount(q.ravel(), t.ravel(), minlength=2*F-1)
                    energy = np.bincount(q.ravel(), (t*t).ravel(), minlength=2*F-1)
                    gain = np.divide(sums, energy, out=np.ones_like(sums), where=energy!=0)[q]
                self.gains.append([float(np.min(gain)), float(np.max(gain))])
                t *= gain
        elif mode in ("dispersive", "slot_equalized", "matched_replay", "fixed_replay"):
            self.build_slot_map()
        else:
            raise ValueError(f"Unsupported writer mode {mode}")

    def build_slot_map(self):
        # Antidiagonal q consists of all pairs (k=q-j,j). A write creates V
        # pump packets by Fourier-transforming their products. On read the
        # residual curvature is accumulated m times by signal, (V-m) by idler,
        # consistent with StaticBlock.final_return. Common center loss and
        # carrier phase are included in one fixed complex trim per guide.
        slots = np.arange(V)
        sums = np.arange(2*F-1)[:, None]
        self.maps = []
        self.lookup = []
        for parity in range(2):
            j = np.arange(parity, F, 2)
            indices = sums - j
            valid = (indices>=0) & (indices<F)
            k = indices.clip(0, F-1)
            amp = self.aperture[k, j] * valid
            write_basis = np.exp(-2j*np.pi*np.outer(slots, j)/F) / V
            pro = np.exp(1j*(2*np.pi*j/F + self.return_phase[0][j] +
                               self.return_phase[1][k])[:, :, None]*slots)
            read = (amp*np.exp(-1j*V*self.return_phase[1][k]))[:, :, None]*pro
            write = write_basis[None, :, :] * amp[:, None, :]
            if self.mode in ("matched_replay", "fixed_replay"):
                # Replay phases are separable in the two optical inputs. This
                # is a hardware change from the plain ramp and fixed error.
                # Matching each pair's own read phase retains residual mixing
                # from the curved (non-orthogonal) order basis.
                m_ref = slots if self.mode == "matched_replay" else np.full(V, (V-1)/2)
                write *= np.exp(-1j*m_ref[None, :, None]*self.return_phase[0][j]
                                +1j*(V-m_ref[None, :, None])*self.return_phase[1][k][:, None, :])
            if self.mode == "slot_equalized":
                # Independent gains by tooth AND slot. Least squares minimises
                # all the in-band coefficient errors on that antidiagonal;
                # unoccupied edge dimensions are excluded. This extra control
                # is an optimistic bound on a shaper; no older packet is read.
                weights = []
                for valid_q, a, b in zip(valid, read, write):
                    if not np.any(valid_q):
                        weights.append(np.zeros(V, complex))
                        continue
                    a = a[valid_q]
                    b = b[:, valid_q]
                    gram = (a.conj().T @ a)*(b.conj() @ b.T)
                    rhs = np.einsum("jm,mj->m", a, b).conj()
                    weights.append(np.linalg.lstsq(gram, rhs, rcond=1e-9)[0])
                weights = np.asarray(weights)
                read *= weights[:, None, :]
                self.gains.append([float(abs(weights).max())])
            maps = read @ write
            if self.mode != "slot_equalized":
                gain = np.trace(maps, axis1=1, axis2=2).sum().conj()/np.vdot(maps,maps).real
                maps *= gain
                self.gains.append([float(abs(gain)), float(np.angle(gain))])
            self.maps.append(maps)
            self.lookup.append((k, valid, j))

    def read_encoded(self, physical_outer):
        """Return native spectral matrix after write and ideal/weak DFG read."""
        if not self.maps_active:
            return self.transfer * physical_outer
        result = np.empty_like(physical_outer)
        for mapping, (k, valid, j) in zip(self.maps, self.lookup):
            original = np.where(valid, physical_outer[k, j], 0.)
            mixed = np.einsum("qji,qi->qj", mapping, original, optimize=False)
            rows, cols = np.nonzero(valid)
            result[k[rows, cols], j[cols]] = mixed[rows, cols]
        return result

    @property
    def maps_active(self):
        return self.mode in ("dispersive", "slot_equalized", "matched_replay", "fixed_replay")

    def delta(self, g, x):
        if self.mode == "ideal":
            return np.outer(g, x)
        physical_outer = np.outer(self.u @ g, self.u @ x)
        generated = self.read_encoded(physical_outer)
        return (self.decode @ generated @ self.u.conj()).real


def finite_word_delta(g, x, *, prefix_ps=0., samples=2112):
    """Isolate the effect of true-delay slip at an otherwise flat weak mixer.

    X has a cyclic prefix followed by one original word; G occupies [0,T).
    The two modes use the same ideal reference clock. Integrate the generated
    field within G's word, keep the pump grid, and perform the ideal DFG read.
    """
    if samples % F:
        raise ValueError("Use an integer number of samples per native time bin.")
    u = native_encoder()
    X, G = u @ x, u @ g
    m = np.arange(V)
    teeth = np.arange(F)
    t = (np.arange(samples)+.5)/samples
    time_unit_ps = 1000/24
    overlap = t[None, :] >= m[:, None]/F - prefix_ps/time_unit_ps
    # Midpoint sample Fourier convention keeps the extracted k+j aligned.
    sampled_phase = np.exp(1j*np.pi*np.arange(samples)/samples)
    error_wave = np.fft.ifft(G*sampled_phase[:F], n=samples)*samples
    C = np.zeros((F,F), complex)
    for parity in range(2):
        idx = teeth[parity::2]
        delayed = np.exp(-2j*np.pi*np.outer(m,idx)/F)
        spec = np.zeros((V,F), complex)
        spec[:,idx] = delayed*X[idx]*sampled_phase[idx]
        x_wave = np.fft.ifft(spec,n=samples,axis=1)*samples
        generated = np.fft.fft(overlap*x_wave*error_wave,axis=1)*sampled_phase.conj()/samples
        # 263 productive sum addresses and four physical guard positions:
        # only native j+k enter this ideal band-selected DFG read.
        phase = delayed.conj()
        q = teeth[:,None]+idx
        C[:,idx] = np.einsum("mkj,mj->kj",generated[:,q],phase)/V
    return (u.conj().T@C@u.conj()).real


def direct_reference(g, x, writer):
    """Independent 66-visit read/write calculation without precontracted slot maps."""
    u = writer.u
    X, G = u @ x, u @ g
    rows = np.arange(F)[:, None]
    C = np.zeros((F,F), complex)
    for p in range(2):
        j = np.arange(p,F,2)
        q = rows+j
        amp = writer.aperture[:,j]
        if writer.mode in ("matched_replay","fixed_replay","dispersive"):
            mag,phase = writer.gains[p]
            trim = mag*np.exp(1j*phase)
        elif writer.mode == "scalar":
            trim = writer.gains[p][0]
        else:
            raise ValueError(writer.mode)
        for m in range(V):
            wphase = np.broadcast_to(np.exp(-2j*np.pi*m*j/F),q.shape).copy()
            rphase = wphase.conj().copy()
            if writer.mode in ("matched_replay","fixed_replay","dispersive"):
                ps,pi = writer.return_phase
                rphase *= np.exp(1j*m*ps[j] - 1j*(V-m)*pi[:,None])
                if writer.mode in ("matched_replay","fixed_replay"):
                    ref = m if writer.mode == "matched_replay" else (V-1)/2
                    wphase *= np.exp(-1j*ref*ps[j]+1j*(V-ref)*pi[:,None])
            pair = amp*G[:,None]*X[j]*wphase
            sums = np.zeros(2*F-1,complex)
            np.add.at(sums,q,pair)
            C[:,j] += trim*amp*sums[q]*rphase/V
    return (u.conj().T @ C @ u.conj()).real


def diagnostics(deltas, truths):
    x, y = np.array(truths), np.array(deltas)
    dot = float(np.vdot(x,y).real)
    xpow,ypow = float(np.vdot(x,x).real),float(np.vdot(y,y).real)
    errs = np.linalg.norm(y-x,axis=(1,2))/np.linalg.norm(x,axis=(1,2))
    return dict(frobenius_relative_rms=float(np.linalg.norm(y-x)/np.sqrt(xpow)),
                directional_cosine=dot/np.sqrt(xpow*ypow),
                projected_gain=dot/xpow,worst_individual=float(errs.max()))


def benchmark():
    # No calibration examples from this draw are used to set the gain.
    rng=np.random.default_rng(854203)
    pairs=[rng.normal(size=(2,N)) for _ in range(64)]
    truths=[np.outer(g,x) for g,x in pairs]
    rows={}
    for mode in ("scalar","tooth","fixed_replay","dispersive","matched_replay","slot_equalized"):
        writer=SFGWriter(mode)
        deltas=[writer.delta(g,x) for g,x in pairs]
        row=diagnostics(deltas,truths)
        row["fixed_trim_ranges_or_complex_gains"] = writer.gains
        if mode in ("scalar","dispersive","fixed_replay","matched_replay"):
            raw=direct_reference(*pairs[0], writer)
            row["explicit_66_slot_check"]=float(np.linalg.norm(raw-deltas[0])/np.linalg.norm(truths[0]))
            assert row["explicit_66_slot_check"] < 1e-10
        rows[mode]=row
    flat_controls={}
    for fraction in (.0,.01,.025,.05,.1,.25,.5,1.):
        writer=SFGWriter("dispersive", fraction)
        estimates=[writer.delta(g,x) for g,x in pairs[:16]]
        flat_controls[str(fraction)] = diagnostics(estimates,truths[:16])
    window={}
    for prefix in (0.,5.,10.,15.,20.518,21.):
        guesses=[finite_word_delta(g,x,prefix_ps=prefix) for g,x in pairs[:16]]
        window[str(prefix)]=diagnostics(guesses,truths[:16])
    assert window["21.0"]["frobenius_relative_rms"] < 1e-10
    modes=coupon_fields()
    result=dict(dimensions=dict(logical=N,teeth=F,slots_per_parity=V,parities=2,grid_GHz=24),
                material_proxy=str(CARD.relative_to(HERE.parents[3])), dtype="complex128",
                seed=854203,independent_gaussian_updates=len(pairs),material=rows,
                residual_return_phase_fraction=flat_controls,
                dispersion_sensitivity_examples=16,
                finite_word_cyclic_prefix_ps=window,finite_word_examples=16,
                minimum_cyclic_prefix_ps=(V-1)*1000/(24*F),
                min_material_field_aperture=float(modes[0].min()),
                maximum_absolute_per_lap_phase_rad=[float(np.max(np.abs(phi))) for phi in modes[1]],
                assumptions=[
                    "Weak uniform 0.75 mm TE0/TE1 intermodal active coupon; first-order active group mismatch; separate-return delays have no measured transfer. Type-II polarization design needs its own dispersion data.",
                    "Centered propagation phase; equal compensated common loss and known timing. Include reciprocal weak write and read phase matching. No absolute power, finite write SNR, optical read noise, saturation, pump depletion, retention, cross-polarized leakage or physical device validation.",
                    "Dispersive scenario uses native, in-band signal/idler phase curve from the archived common return including final idler lap. Read gain optimized once per parity independent of the examples. This is not the archived fully loaded forward simulator.",
                    "Slot_equalized is an unbounded per-(sum tooth,visit,parity) least-squares trim on already generated SFG light for in-band matrix fidelity. Evaluate noise/dynamic range separately. Matched replay gives X and G additional wavelength AND visit dependent phases, beyond the schematic.",
                    "Finite-word test isolates literal delayed finite X and a synchronous single-period G. Hard time window, ideal parity separation, unseeded flat weak mixing and DFG read, ideal guard filtering. Sufficient prefix extends X with its own periodic waveform; equivalent synchronized spectral preparation can avoid envelope slip.",
                ])
    HERE.joinpath("write_model.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for mode,row in rows.items():
        print(mode, row["frobenius_relative_rms"],row["directional_cosine"], row["projected_gain"])
    print("prefix",[(p, round(v["frobenius_relative_rms"],4)) for p,v in window.items()])
    print("curvature",[(p, round(v["frobenius_relative_rms"],4)) for p,v in flat_controls.items()])


if __name__=="__main__":
    benchmark()
