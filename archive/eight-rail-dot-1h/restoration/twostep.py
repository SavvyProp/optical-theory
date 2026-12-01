"""Two physical PPLN amplifiers in sequence per output rail with separate reservoirs."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from amplifier import NativePSA,logical_coordinates
from cascade import pump_settings

class OutputPair:
    def __init__(self,first,last,seed,link_db=.15,*,photo_noise=True):
        self.first=NativePSA(first,seed+16111,photo_noise=photo_noise)
        self.last=NativePSA(last,seed+32653,photo_noise=photo_noise)
        self.photo_noise=photo_noise
        self.cell=self.last.cell
        self.settings=self.last.settings
        self.fs,self.ns=self.last.fs,self.last.ns
        self.rail_trim=self.first.rail_trim*self.last.rail_trim
        self.vacuum=self.last.vacuum
        self.spectrum_to_wave=self.last.spectrum_to_wave
        self.wave_to_spectrum=self.last.wave_to_spectrum
        self.link_db=link_db
        self.link=10**(-link_db/20)
        self.signal_peak=[]
        self.loaded_gains=[]
        # Record the launched pump field for the seeded trajectory on stage 2.
        # This gives its coherent output at the actual instantaneous reservoir
        # state while the quantum trajectory drives the subsequent read.
        original=self.last.cell.in_guide
        def capture(low,incident,rng,quantum,full_pump=False):
            if not quantum:self._incident=incident.copy()
            return original(low,incident,rng,quantum,full_pump)
        self.last.cell.in_guide=capture
        self._last_propagate=original

    def apply(self,field):
        middle,coherent=self.first.apply(field)
        raw=self.link*middle
        if self.photo_noise:raw=raw+self.last.vacuum(middle.shape,1-self.link**2)
        final,_=self.last.apply(raw)
        # Reuse the evolving reservoir's actual pump and reference phase.
        # The replay does not update the reservoir, pump meter or noise RNG.
        z=self.last.cell
        low=z.launch_low(self.link*coherent,z.rng_opa,False)
        low,_,_=self._last_propagate(low,self._incident,z.rng_opa,False,True)
        clean=z.terminal(low)
        def modes(w):
            return logical_coordinates(self.wave_to_spectrum(w)).real.ravel()
        u,v,x,y=map(modes,(field,coherent,self.link*coherent,clean))
        def gain(a,b):
            return float(20*np.log10(max(1.e-15,abs(a@b)/max(1.e-25,a@a))))
        self.loaded_gains.append((gain(u,v),gain(x,y)))
        photon_j=6.62607015e-34*299792458/1540e-9
        self.signal_peak.append(float(np.max(abs(middle)**2)*self.settings.brightness*photon_j/(z.T*1e-12)))
        return final,clean

    def meter(self):
        a,b=self.first.meter(),self.last.meter()
        return dict(stages=[a,b],total_guides=16,independent_reservoirs=16,
            budget_vectors=self.settings.reads,link_db=self.link_db,
            first_target_net_db=self.first.settings.nominal_gain_db,
            second_target_net_db=self.last.settings.nominal_gain_db,
            loaded_gain_minimum_db=np.min(self.loaded_gains,axis=0).tolist(),
            loaded_gain_median_db=np.median(self.loaded_gains,axis=0).tolist(),
            supplied_fj_mac=a['supplied_fj_mac']+b['supplied_fj_mac'],
            cold_source_optical_pj=a['cold_source_optical_pj']+b['cold_source_optical_pj'],
            hot_source_optical_pj=a['hot_source_optical_pj']+b['hot_source_optical_pj'],
            actual_peak_w_per_guide=max(a['actual_peak_w_per_guide'],b['actual_peak_w_per_guide']),
            actual_interstage_native_peak_w=max(self.signal_peak))

def output_pair(s,p,seed,*,photo_noise=True):
    """Build at the native output boundary. s may be a root System or SimpleNamespace.

    Optional system parameters are pair_first_db, pair_first_mm, pair_last_mm,
    pair_first_coupler, pair_last_coupler, pair_link_db, pair_first_feed,
    pair_last_feed, pair_first_cold, pair_last_cold. The first guide accepts all
    low-band output frequencies; the second applies the usual terminal filter.
    """
    base=pump_settings(p)
    if base.group!=1:raise ValueError('A two-step system uses independent pumps on each of the 16 guides.')
    total=p.loss_db+p.output_nominal_extra_db
    first_db=getattr(s,'pair_first_db',20.)
    link=getattr(s,'pair_link_db',.15)
    last_db=total-first_db+link
    # link loss is made up in the chosen second-stage nominal gain; it also
    # acts explicitly on the optical field and contributes its vacuum at runtime.
    first=replace(base,nominal_gain_db=first_db,length_mm=getattr(s,'pair_first_mm',5.0),
           coupling=getattr(s,'pair_first_coupler',.68),terminal_order=0,
           feed_loading=getattr(s,'pair_first_feed',1.0)*p.output_feed_loading*10**(-(last_db-link)/10),
           cold_amplitude_scale=getattr(s,'pair_first_cold',1.0))
    last=replace(base,nominal_gain_db=last_db,length_mm=getattr(s,'pair_last_mm',2.4),
           coupling=getattr(s,'pair_last_coupler',.57),
           feed_loading=getattr(s,'pair_last_feed',1.0)*p.output_feed_loading,
           cold_amplitude_scale=getattr(s,'pair_last_cold',1.0))
    if hasattr(s,'pair_reference_rms'):
        first=replace(first,phase_reference=s.pair_reference_rms)
        last=replace(last,phase_reference=s.pair_reference_rms)
    if hasattr(s,'pair_loop_phase_rms'):
        first=replace(first,phase_noise=s.pair_loop_phase_rms)
        last=replace(last,phase_noise=s.pair_loop_phase_rms)
    return OutputPair(first,last,seed,link,photo_noise=photo_noise)
