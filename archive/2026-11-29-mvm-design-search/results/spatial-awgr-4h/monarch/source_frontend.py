"""Finite precision, supported refill spectrum, and flat-comb carving costs.

The system boundary accepts optical input/weights. The direct synthesized
field is charged at the existing source efficiency. The alternative flat-comb
case independently prices rejected optical teeth of a lossy amplitude shaper.
"""
import numpy as np
from loaded_fit import LoadedTaper


class SourceTaper(LoadedTaper):
    def __init__(self,c,w,device):
        super().__init__(c,w,device);v=np.array(self.pumps);F=self.fs
        full=np.fft.fft(v,axis=-1)/F;self.support=abs(full)>max(1e-14,abs(full).max()*1e-9)
        z=full.copy();nb=c.get('source_IQ_bits',0);rng=np.random.default_rng(device+987215)
        if nb:
            scale=np.maximum(abs(z.real),abs(z.imag))
            if c.get('DAC_scale','global')=='lane':scale=np.max(scale,axis=-1,keepdims=True)
            else:scale=np.max(scale)
            scale=np.maximum(scale,1e-20)/(2**(nb-1)-1)
            z=scale*(np.rint(z.real/scale)+1j*np.rint(z.imag/scale))
        ph=c.get('shaper_rms_phase',0.);gain=c.get('shaper_rms_amplitude',0.)
        z*=np.exp(1j*rng.normal(0,ph,z.shape)+rng.normal(0,gain,z.shape))
        self.program_rms=float(np.linalg.norm(z-full)/max(1e-30,np.linalg.norm(full)))
        self.pumps=list(np.fft.ifft(z,axis=-1)*F)

    def finalize_return(self,mean):
        c=self.c;F=self.fs;mask=np.array(self.pumps);mu=np.array(mean);R=c['reads'];a=self.refamp;r=c['coupler']
        cold=mask/np.sqrt(1-r*r) if R>1 else mask
        requested=mask-a*mu
        spec=np.fft.fft(requested,axis=-1)/F;refill=np.fft.ifft(spec*self.support,axis=-1)*F if c.get('strict_source',True) else requested
        effective=(mask-refill)/a if a else mu
        hot=refill/np.sqrt(1-r*r);charge=self.slope*.25
        def account(field):
            coeff=np.fft.fft(field,axis=-1)/F;power=abs(coeff)**2;peak=np.max(power,axis=-1);direct=power.sum()/charge
            widths=self.support.sum(axis=-1);carve=np.sum(widths*peak)/charge
            # Every temporal site sees the same physically populated optical
            # carrier bank whose span equals the globally addressed union.
            axis=np.rint(self.axis).astype(int);glob=set()
            for q in range(self.m):glob.update((self.offsets[q]+axis[self.support[:,q].any(axis=0)]).tolist())
            global_energy=len(glob)*peak.sum()/charge
            common_intensity=len(glob)*peak.max()*peak.size/charge
            return dict(direct_pJ=float(direct),per_mask_flat_comb_pJ=float(carve),per_mask_flat_global_grid_pJ=float(global_energy),shared_flat_fixed_power_pJ=float(common_intensity),
                optical_peak_charging_drive_W=float(abs(field).max()**2/(self.slope*(1000/c['pitch']))),programmed_max_pump_W=float(abs(mask).max()**2/(self.slope*(1000/c['pitch']))),
                private_relative_efficiency=float(direct/max(1e-30,carve)),max_address_count=int(widths.max()),union=len(glob))
        cut=spec*np.logical_not(self.support);self.source_ledger=dict(input_masks_per_frame=len(mask)*self.m,complex_programmed_coefficients=int(self.support.sum()),
          quantized_nonzero_coefficients=int(np.sum((abs(np.fft.fft(mask,axis=-1)/F)>1e-11)&self.support)),source_program_rms=self.program_rms,
          warm_requested_outside_program_power_fraction=float(np.sum(abs(cut)**2)/max(1e-30,np.sum(abs(spec)**2))),strict_injection_support=c.get('strict_source',True),cold=account(cold),warm=account(hot))
        return list(effective)
