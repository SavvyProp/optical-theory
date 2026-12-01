"""Finite-pulse, recycled-pump restoration of the eight native optical rails.

Both optical reference planes carry the signed-real 1024-coordinate native code.
Standalone use idealizes the dot circuit as a calibrated field operator. Other
solvers can hand an arbitrary complex rail spectrum or three-word camera record
directly to the same nonlinear amplifier and preserve its hot pump state.
"""
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]
PARAM = ARCHIVE / "2026-11-29-mvm-design-search/results/spatial-awgr-4h/parametric"
TRAIN = ARCHIVE / "2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation"
MONARCH = ARCHIVE / "2026-11-29-mvm-design-search/results/spatial-awgr-4h/monarch"
_import_path = sys.path.copy()
sys.path[:0] = [str(PARAM), str(TRAIN), str(MONARCH), str(ARCHIVE / "eight-rail-energy-3h")]
from restorer import Config, OPA, UnfilteredPump
from tile_packet import band, group_delay
from serial_pump import Chain, SerialPump
from ledger import opa_meter
from write_model import native_encoder
# The legacy modules add their own search paths while loading. Restore the
# caller's paths so similarly named campaign utilities never shadow one another.
sys.path[:] = _import_path

PORT = native_encoder()
RAILS, F, D = 8, 132, 128
N = RAILS * D
HPJ = 6.62607015e-34 * 299792458. / 1540e-9 * 1e12
REFERENCE = json.loads((PARAM / "size-refine-96-fixed.json").read_text())["o"]


@dataclass(frozen=True)
class Pump:
    nominal_gain_db: float = 40.
    length_mm: float = 4.
    coupling: float = .5662897437165507
    return_db: float = 1.7
    reads: int = 2048
    guard_ps: float = 3.
    feed_loading: float = 1.
    terminal_pad: float = 8.
    terminal_order: int = 4
    brightness: float = 500000.
    # 3x/4x samples per tooth resolves complete 3-word records, including guard light.
    oversample: int = 4
    slices: int = 5
    steps: int = 4
    phase_noise: float = .009
    phase_reference: float = .035
    eta_shg_Wcm2: float = 20.44
    group: int = 1
    length_ratio: float = 1.10
    handoff_db: float = .35
    cold_amplitude_scale: float = 1.


def native_spectra(logical):
    """One or more arbitrary complex logical vectors -> native rail spectra."""
    logical = np.asarray(logical).reshape(-1, RAILS, D)
    return logical @ PORT.T


def logical_coordinates(spectra):
    return (np.asarray(spectra).reshape(-1, RAILS, F) @ PORT.conj()).reshape(-1, N)


class NativePSA:
    """Dot-circuit interface. waveforms (...,8,3*FS) or spectra (...,8,132)."""
    def __init__(self, settings, seed=17, *, photo_noise=True):
        self.settings = p = settings
        cfg = Config(modes=RAILS, teeth=F, parallel=1, bright=p.brightness,
                     gain_db=p.nominal_gain_db, trim_db=0., cap_db=p.nominal_gain_db,
                     samples_per_tooth=p.oversample, min_samples=p.oversample*F,
                     spacing_ghz=24., code="flat", noise=photo_noise, vacuum=True,
                     slot_ps=200., terminal_pad=p.terminal_pad, terminal_roll=2.)
        # Every entry is optical light at the pump feed coupler; no source markup.
        optic = replace(OPA(**REFERENCE), pump_wall=1., pump_excess_db=0.,
                        eta_shg_Wcm2=p.eta_shg_Wcm2,
                        length_mm=p.length_mm, coupling=p.coupling,
                        return_db=p.return_db, reservoir_reads=p.reads,
                        guard_ps=p.guard_ps, phase_noise_rad=p.phase_noise,
                        reference_phase_rad=p.phase_reference, fit_depletion=p.feed_loading,
                        slices=p.slices, steps_per_slice=p.steps)
        if p.group==1:
            c=UnfilteredPump(cfg, seed, opa=optic)
            self.rail_trim=np.ones(RAILS)
        else:
            chain=Chain(group=p.group,length_ratio=p.length_ratio,high_link_db=p.handoff_db)
            c=SerialPump(cfg,seed,opa=optic,chain=chain)
            self.rail_trim=c.row_factors.reshape(RAILS,F)[:,0].copy()
        self.cell = c
        self.fs, self.ns = c.fs, c.ns
        bandwidth = (F-1)/2+p.terminal_pad
        c.out_filter = band(c.f, F, bandwidth, p.terminal_order,
                            group_delay(bandwidth, p.terminal_order))
        if p.group>1:
            for z in c.cells:
                z.out_filter=c.out_filter
            # SerialPump already injects post-deskew loss through |H|^2.
            # Complete the remaining vacuum modes at each actual output.
            tpost=np.tile(c.at_post,RAILS//p.group)
            variance_at_output=(1-tpost**2)+tpost**2*c.at_out**2
            self.vacuum_complement=np.sqrt(np.maximum(0.,1-variance_at_output[:,None]*abs(c.out_filter)**2))
        else:
            self.vacuum_complement = np.sqrt(np.maximum(0., 1-abs(c.at_out*c.out_filter)**2))
        self.rng = np.random.default_rng(seed+36047)
        self.photo_noise = photo_noise
        self.peaks = []
        # UnfilteredPump evaluates its seeded and noisy trajectories using the
        # same circulating high field. Meter the actual incident wave once/call.
        self.current_peaks = []
        def attach(z):
            original=z.in_guide
            def metered(low, incident, rng, quantum, full_pump=False):
                result = original(low, incident, rng, quantum, full_pump)
                self.current_peaks.append(float(np.max(abs(incident)**2)/(z.slope_opa*z.T)))
                return result
            z.in_guide=metered
        for z in (c.cells if p.group>1 else (c,)):
            attach(z)
        self.input_energy_trace = []
        self.return_energy_trace = []
        self.output_energy_trace = []
        self.injected_energy_trace = []

    def spectrum_to_wave(self, teeth):
        teeth = np.asarray(teeth, complex).reshape(-1, RAILS, F)
        field = np.zeros((len(teeth), RAILS, self.ns), dtype=complex)
        field[..., self.cell.sl] = np.fft.ifft(teeth, n=self.fs, axis=-1)*self.fs
        return field

    def wave_to_spectrum(self, field):
        return np.fft.fft(field[..., self.cell.sl], axis=-1)[..., :F]/self.fs

    def vacuum(self, shape, relative_variance=1.):
        return np.sqrt(relative_variance*self.fs/(4*self.settings.brightness))*(
            self.rng.normal(size=shape)+1j*self.rng.normal(size=shape))

    def apply(self, wave):
        """Return noisy/clean complete physical output. Every call is one vector read."""
        if wave.shape != (1, RAILS, self.ns):
            raise ValueError("One read must supply one eight-rail three-word optical field.")
        self.current_peaks.clear()
        c=self.cell
        attr="r" if self.settings.group==1 else "high0"
        reference=getattr(c,attr)
        cold=self.settings.cold_amplitude_scale if c.opacalls%self.settings.reads==0 else 1.
        # Only the physically supplied start pulse changes. The independently
        # established fixed hot feed and coupler are held constant.
        setattr(c,attr,reference*cold)
        try:
            y, clean, _, _, _ = c.amplify(wave, None, self.rng)
        finally:
            setattr(c,attr,reference)
        self.last_cold_amplitude_scale=cold
        if self.photo_noise:
            y = y + self.cell.advance(self.vacuum(y.shape), self.vacuum_complement)
        self.peaks.append(max(self.current_peaks))
        self.input_energy_trace.append(float(np.mean(np.sum(abs(wave)**2,axis=-1))*HPJ*
                                                  self.settings.brightness/self.fs))
        row=self.cell.ledger[-1]
        self.return_energy_trace.append(row.get("all_return_optical_pj_per_rail",
                                             row.get("return_pj_per_group",0.)/self.settings.group))
        self.injected_energy_trace.append(row.get("incident_optical_pj_per_rail",
                                             row.get("incident_pj_per_group",0.)/self.settings.group))
        self.output_energy_trace.append(float(np.mean(np.sum(abs(y)**2,axis=-1))*HPJ*
                                                self.settings.brightness/self.fs))
        return y, clean

    def meter(self):
        group=self.settings.group
        if group==1:
            meter=opa_meter(self.cell)
        else:
            factor= (RAILS//group)* self.cell.winenergy/(1-self.cell.o.coupling**2)
            meter=dict(cold_source_optical_pj=self.cell.high0**2*factor,
                       hot_source_optical_pj=self.cell.feed_chain**2*factor)
        n = self.settings.reads
        legacy_cold=meter["cold_source_optical_pj"]
        meter["cold_source_optical_pj"]*=self.settings.cold_amplitude_scale**2
        supplied = (meter["cold_source_optical_pj"] +
                    (n-1)*meter["hot_source_optical_pj"])/n
        legacy_cost=self.cell.ledger[-1].get("restorer_wall_pj",self.cell.ledger[-1].get("cost"))
        legacy_expected=(legacy_cold*self.last_cold_amplitude_scale**2+(n-1)*meter["hot_source_optical_pj"])/n
        if not math.isclose(legacy_expected,legacy_cost, rel_tol=1e-9):
            raise ValueError("Single and grouped pump meters failed conservation.")
        def per_rail_incident(s):
            return s.get("incident_optical_pj_per_rail",s.get("incident_pj_per_group",0.)/group)
        i=np.asarray(self.injected_energy_trace)
        e=np.asarray(self.return_energy_trace)
        # In the fixed coherent coupler, excess incident + attenuated return
        # field leaves via the second output. Cold reset dumps old pump energy.
        cold=np.arange(len(i))%n==0
        available_return=10**(-self.settings.return_db/10)*np.roll(e,1)
        available_return[cold]=0.
        source=np.where(cold,meter["cold_source_optical_pj"],meter["hot_source_optical_pj"])/RAILS
        unused=source+available_return-i
        loss=i+np.asarray(self.input_energy_trace)-e-np.asarray(self.output_energy_trace)
        if unused.min() < -1e-7:
            raise ValueError("Refill could not supply observed incident pump energy.")
        return dict(supplied_fj_mac=supplied*1000/N**2, budget_vectors=n, **meter,
                    mean_guide_and_ports_absorbed_or_rejected_pj_per_rail=float(loss.mean()),
                    min_guide_and_ports_balance_pj_per_rail=float(loss.min()),
                    min_unused_coupler_output_pj_per_rail=float(unused.min()),
                    mean_measured_hot_return_fraction=(float(np.mean(e[1:]/i[1:])) if len(i)>1 else None),
                    independent_reservoirs=RAILS//group, required_rail_amplitude_compensation=self.rail_trim.tolist(),
                    actual_peak_w_per_guide=max(self.peaks),
                    cold_peak_w_per_guide=(self.cell.r*self.settings.cold_amplitude_scale)**2/(self.cell.slope_opa*self.cell.T),
                    mean_input_pj_per_rail=float(np.mean(self.input_energy_trace)),
                    mean_return_pj_per_rail=float(np.mean(self.return_energy_trace)),
                    first_incident_pj_per_rail=per_rail_incident(self.cell.ledger[0]),
                    last_incident_pj_per_rail=per_rail_incident(self.cell.ledger[-1]))


class ParallelPSA:
    """Coherently split, amplify and recombine K copies of every native rail."""
    def __init__(self, settings, seed, copies, insertion_db=.15):
        if copies not in (2,4,8,16,32):
            raise ValueError("Parallel optical cells require a specified complete splitter tree.")
        self.copies=copies
        self.cells=[NativePSA(settings,seed+7919*k) for k in range(copies)]
        self.one=self.cells[0]
        self.cell=self.one.cell
        self.fs,self.ns=self.one.fs,self.one.ns
        self.rail_trim=self.one.rail_trim
        self.t=10**(-insertion_db/20)
        self.insertion_db=insertion_db
        self.spectrum_to_wave=self.one.spectrum_to_wave
        self.wave_to_spectrum=self.one.wave_to_spectrum
        self.vacuum=self.one.vacuum

    def apply(self,wave):
        # Inverse projection puts independent dark-port vacuum in the K-1
        # orthogonal input combinations while preserving the shared active word.
        v=self.one.vacuum((self.copies,*wave.shape))
        dark=v-v.mean(axis=0,keepdims=True)
        split=(wave/np.sqrt(self.copies)+dark)*self.t
        split+=self.one.vacuum(split.shape,1-self.t**2)
        ys,cleans=zip(*(c.apply(row) for c,row in zip(self.cells,split)))
        clean=self.t*np.sum(cleans,axis=0)/np.sqrt(self.copies)
        y=self.t*np.sum(ys,axis=0)/np.sqrt(self.copies)+self.one.vacuum(wave.shape,1-self.t**2)
        return y,clean

    def meter(self):
        rows=[z.meter() for z in self.cells]
        r=dict(rows[0],parallel_copies=self.copies,splitter_insertion_db=self.insertion_db,
               combiner_insertion_db=self.insertion_db)
        for key in ("supplied_fj_mac","cold_source_optical_pj","hot_source_optical_pj",
                    "independent_reservoirs"):
            r[key]=sum(m[key] for m in rows)
        for key in ("mean_guide_and_ports_absorbed_or_rejected_pj_per_rail",
                    "first_incident_pj_per_rail","last_incident_pj_per_rail",
                    "mean_input_pj_per_rail","mean_return_pj_per_rail","mean_measured_hot_return_fraction"):
            r[key]=float(np.mean([m[key] for m in rows]))
        for key in ("min_unused_coupler_output_pj_per_rail","min_guide_and_ports_balance_pj_per_rail"):
            r[key]=min(m[key] for m in rows)
        r["actual_peak_w_per_guide"]=max(m["actual_peak_w_per_guide"] for m in rows)
        return r


class CascadedPSA:
    """Two independently pumped low-gain native amplifiers on each of eight rails."""
    def __init__(self,first,second,seed):
        self.banks=[NativePSA(first,seed),NativePSA(second,seed+451731)]
        self.rail_trim=self.banks[0].rail_trim*self.banks[1].rail_trim

    def apply(self,wave):
        w,_=self.banks[0].apply(wave)
        return self.banks[1].apply(w)

    def meter(self):
        measures=[b.meter() for b in self.banks]
        return dict(stages=measures,independent_reservoirs=sum(m['independent_reservoirs'] for m in measures),
                    supplied_fj_mac=sum(m['supplied_fj_mac'] for m in measures),
                    actual_peak_w_per_guide=max(m['actual_peak_w_per_guide'] for m in measures))
