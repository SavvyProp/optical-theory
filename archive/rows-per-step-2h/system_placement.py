"""Place each independently pumped native PSA before its final destination delay."""
from dataclasses import replace
import numpy as np

import system as archive
from system import F, RAILS, T
from schedule import C_MM_PS, NATIVE_NG, FIBER_NG


def destination_phase(schedule,slot_ps,fs,chip_beta2,fiber_beta2):
    """GVD after fitting the carrier phase and group delay of each arm."""
    lag=np.array(schedule['delay_steps_by_level'])*slot_ps
    levels=schedule['fiber_levels']
    residual=np.where(np.arange(3)<levels, lag*C_MM_PS/FIBER_NG*fiber_beta2,
                      lag*C_MM_PS/NATIVE_NG*chip_beta2)
    early=(np.arange(RAILS)[:,None]&np.array([4,2,1]))==0
    beta_length=early @ residual
    om2=(2*np.pi*(np.fft.fftfreq(3*fs,T/fs)-(F-1)/(2*T)))**2
    return np.exp(.5j*1e-6*beta_length[:,None]*om2)


class PreDeskew:
    """Eight independent one-rail pump settings; duplicated numerical lanes share no light."""
    def __init__(self,s,candidate,seed,schedule,settings):
        if s.output_amp_group!=1 or s.output_stages!=1:
            raise ValueError("The pre-deskew restorer currently represents independent single-rail PSAs.")
        losses=np.asarray(schedule['destination_loss_db'])
        self.power=10**(-losses/10)
        amount=settings.get('amplifier_compensation',1.)
        self.matrix_loss=(1.-amount)*losses
        self.banks=[]
        for r,loss in enumerate(losses):
            load_pwr=10**(loss/10)
            local=replace(candidate,loss_db=candidate.loss_db+amount*loss,
                          output_feed_loading=candidate.output_feed_loading*load_pwr)
            self.banks.append(archive.output_amplifier(s,local,seed+99137*r))
        self.prototype=self.banks[0]
        self.transmit=np.sqrt(self.power)[None,:,None]
        self.phase=destination_phase(schedule,s.slot_ps,self.prototype.fs,
            settings.get('chip_beta2',-13.),settings.get('fiber_beta2',-21.7))
        self.var=1-self.power[None,:,None]
        self.fs,self.ns=self.prototype.fs,self.prototype.ns
        self.cell=self.prototype.cell
        self.spectrum_to_wave=self.prototype.spectrum_to_wave
        self.wave_to_spectrum=self.prototype.wave_to_spectrum
        self.rail_trim=self.prototype.rail_trim
        self.vacuum=self.prototype.vacuum

    def apply(self,wave):
        noisy=[]; coherent=[]
        for r,bank in enumerate(self.banks):
            # The archived 8-parallel kernel has independent physical paths and
            # per-path pump histories. Tile this one native rail solely to reuse
            # its public entry point; select one replica and meter one eighth.
            y,z=bank.apply(np.broadcast_to(wave[:,r:r+1],wave.shape))
            noisy.append(y[:,r]);coherent.append(z[:,r])
        def propagate(branch):
            v=np.stack(branch,axis=1)*self.transmit
            return np.fft.ifft(np.fft.fft(v,axis=-1)*self.phase,axis=-1)
        field=propagate(noisy)+self.vacuum(wave.shape,self.var)
        return field,propagate(coherent)

    def meter(self):
        meters=[b.meter() for b in self.banks]
        return dict(supplied_fj_mac=float(np.mean([m['supplied_fj_mac'] for m in meters])),
                    actual_peak_w_per_guide=max(m['actual_peak_w_per_guide'] for m in meters),
                    per_rail_pump_fj_mac=[m['supplied_fj_mac']/RAILS for m in meters],
                    actual_gain_db=[b.settings.nominal_gain_db for b in self.banks],
                    attenuation_db=(-10*np.log10(self.power)).tolist())
