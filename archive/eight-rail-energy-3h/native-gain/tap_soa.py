"""Conditional interferometric local gain with all power at the orthogonal output terminated."""
import argparse
from dataclasses import asdict,dataclass,replace
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import replay_gain as rg


@dataclass(frozen=True)
class Tap:
    fraction: float=.10
    coupler_loss_db: float=.10
    bypass_loss_db: float=.025
    relative_phase_rad: float=0.
    trim_control_mw_per_site: float=1.
    extra_site_mm2: float=.25
    gross_gain_db_limit: float=7.

    def __post_init__(self):
        if not 0<self.fraction<1 or any(not math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Tap fraction must be interior and all optical parameters finite.')
        if min(self.coupler_loss_db,self.bypass_loss_db,self.trim_control_mw_per_site,self.extra_site_mm2)<0:
            raise ValueError('Passive loss, area and bias must be nonnegative.')

    @property
    def splitter(self):return 10**(-self.coupler_loss_db/10)

    @property
    def bypass_amp(self):return 10**(-self.bypass_loss_db/20)


def gain_needed(tap,access,net_db):
    """Phase-matched gross SOA power gain needed for the programmed composite module."""
    active=(10**(net_db/20)/tap.splitter-(1-tap.fraction)*tap.bypass_amp)/tap.fraction
    gross=(active/access)**2
    if 10*math.log10(gross)>tap.gross_gain_db_limit:
        raise ValueError('The active branch exceeds the target small-signal gain budget.')
    return gross


def ports(tap,access,gain,open_gain,alpha):
    p=tap.fraction
    phase=tap.relative_phase_rad-.5*alpha*np.log(gain/open_gain)
    branch=access*np.sqrt(gain)*np.exp(1j*phase)
    through=tap.splitter*((1-p)*tap.bypass_amp+p*branch)
    dark=tap.splitter*np.sqrt(p*(1-p))*(tap.bypass_amp-branch)
    return through,dark


def calibration(soa,tap,amp,guide,n):
    correction=np.ones(n,complex)
    if not soa.initial_signal_reference_pj:return correction
    e=soa.initial_signal_reference_pj
    access=10**(-soa.insertion_db/20)
    g0=gain_needed(tap,access,soa.signal_net_db)
    program=10**(soa.programmed[0]/10)
    for t in range(1,n):
        gain=rg.gross_gain(g0,e,soa.esat_pj)
        a,_=ports(tap,access,gain,g0,soa.linewidth_enhancement)
        ratio=a/np.sqrt(program)
        correction[t]=correction[t-1]/ratio.conjugate()
        e*=amp**2*guide*abs(ratio)**2
    return correction


def tap_array(ordinary,soa,credit,tap):
    # The base class applies the inactive mate's ordinary return and records actual source surfaces.
    bare=replace(soa,initial_signal_reference_pj=0.)
    class TapArray(ordinary(bare,credit)):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            if soa.initial_signal_reference_pj:
                adjust=calibration(soa,tap,self.ds,self.guide_power[0],self.passes)
                self.pumps*=adjust[:,None,None]
                peak=float(abs(self.pumps).max());trim=10**(self.settings.mask_db/20)
                self.rec.update(peak_compiled_pump_field_before_trim=peak,
                     programmed_matrix_cold_peak_pump_w=(peak*trim)**2/(self.slope*(1000/self.c['pitch'])),
                     fixed_signal_profile_multiplier_db=(20*np.log10(abs(adjust))).tolist(),
                     fixed_signal_profile_phase_rad=np.unwrap(np.angle(adjust)).tolist())
                self.total_launch_optical_pj=float(np.sum(abs(self.pumps)**2)/(self.FS*self.slope))
            for d in self.rec['local_gain_diagnostics']:
                d['sum_terminated_dark_port_pj']=d['sum_incident_before_tap_pj']=0.

        def passive_return(self,field,arm,amplitude,training):
            turn,which=divmod(self.gain_return_calls,2)
            if which!=arm:raise ValueError('Unexpected tap return order.')
            net=soa.gains[arm]
            if not net or turn==self.passes-1:
                return super().passive_return(field,arm,amplitude,training)
            self.gain_return_calls+=1
            p=tap.fraction;access=self.coupling;programmed=10**(soa.programmed[arm]/10)
            passive=amplitude**2/programmed
            g0=gain_needed(tap,access,net)
            source=np.sum(field.real**2+field.imag**2,axis=-1,keepdims=True)*passive
            source*=rg.replay.HPJ*self.bright/(self.FS*self.norm**2)
            e=source*tap.splitter*p*access
            g=rg.gross_gain(g0,e,soa.esat_pj)
            a,dark=ports(tap,access,g,g0,soa.linewidth_enhancement)
            field*=np.sqrt(passive)*a
            if training:return field
            out_trans=tap.splitter*p*access
            added=(soa.nsp*(g-1)+rg.internal_ase(g,soa.nsp,soa.internal_loss_db))*out_trans
            # Equivalent symmetric variance of the dark input, material and passive reservoirs.
            # For normalized vacuum, N_out=1/2+N_spont. Any amplified sample already contains its input vacuum.
            noise=.5*(1-passive*self.guide_power[arm]*abs(a)**2)+added
            if np.min(noise)<-1e-10:raise ArithmeticError('Unphysical tap amplifier noise channel.')
            field+=self.norm*np.sqrt(2*np.maximum(noise,0))*rg.replay.half_vacuum(self.branch_rng,field.shape,self.FS,self.bright)
            d=self.rec['local_gain_diagnostics'][arm];d['count']+=e.size;d['sum_input_pj']+=float(e.sum());d['sum_energy_per_visit_pj'][turn]+=float(e.sum())
            d['max_input_pj']=max(d['max_input_pj'],float(e.max()));stim=e*(g-1)
            d['max_gross_stimulated_pj']=max(d['max_gross_stimulated_pj'],float(stim.max()));d['sum_gross_stimulated_pj']+=float(stim.sum())
            loaded=20*np.log10(abs(a));d['min_compression_db']=min(d['min_compression_db'],float(loaded.min()-net));d['sum_loaded_net_db']+=float(loaded.sum())
            d['sum_ase_photons_per_mode']+=float(added.sum());d['sum_terminated_dark_port_pj']+=float(np.sum(source*abs(dark)**2))
            d['sum_incident_before_tap_pj']+=float(source.sum())
            return field
    return TapArray


def run(case):
    tap=Tap(**case.get('tap',{}));soa=rg.SOA(**case['soa'])
    # The wrapper reserves the bypass and splitter flight in the SOA equivalent length.
    if soa.equivalent_flight_mm<2.:raise ValueError('Two couplers and a matched through arm need explicit flight.')
    ordinary=rg.active_array
    with patch.object(rg,'active_array',lambda s,c:tap_array(ordinary,s,c,tap)):
        d=rg.run(case)
    total=tap.trim_control_mw_per_site*soa.sites
    for st in d['stages']:
        m=st['raw_meter'];m['local_tap_control_bias_mw']=total;m['rf_bias_mw']+=total
    d=rg.reprice_document(d)
    for a in d['native_gain']['area'].values():
        a['couplers_lock_dump_mm2']=soa.sites*tap.extra_site_mm2;a['occupied_mm2']+=a['couplers_lock_dump_mm2']
    d['native_gain']['tap']=asdict(tap);d['native_gain']['tap_control_bias_w']=total/1000
    d['native_gain']['active_section_gross_small_signal_db']=[10*math.log10(gain_needed(tap,10**(-soa.insertion_db/20),g)) if g else None for g in soa.gains]
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    case=json.loads(a.config.read_text())
    try:result=run(case)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:result=dict(status='rejected',reason=str(e),input=case)
    tmp=a.out.with_suffix('.part');tmp.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n');tmp.replace(a.out)
