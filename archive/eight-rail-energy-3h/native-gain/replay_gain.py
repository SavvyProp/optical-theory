"""Physical native-return SOA comparison using the corrected eight-rail propagation."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import area
from native_route import MODES, REFERENCE_NG, ROUTES, return_loss_budget
from pricing_bridge import reprice_document
import replay


@dataclass(frozen=True)
class SOA:
    signal_net_db: float = 0.
    partial_net_db: float = 0.
    insertion_db: float = 1.
    esat_pj: float = 1.
    nsp: float = 2.5
    bias_mw: float = 32.7
    equivalent_flight_mm: float = 1.5
    linewidth_enhancement: float = 0.
    internal_loss_db: float = 0.
    initial_signal_reference_pj: float = 0.
    signal_program_net_db: float | None = None
    partial_program_net_db: float | None = None

    def __post_init__(self):
        if any(not math.isfinite(v) or v<0 for k,v in asdict(self).items() if "program" not in k):
            raise ValueError("SOA specifications must be finite and nonnegative.")
        if min(self.esat_pj,self.equivalent_flight_mm,self.bias_mw)<=0 or self.nsp<1:
            raise ValueError("A populated SOA requires bias, positive flight, positive saturation energy and nsp >= 1.")

    @property
    def gains(self):
        return (self.signal_net_db,self.partial_net_db)

    @property
    def programmed(self):
        measured=(self.signal_program_net_db,self.partial_program_net_db)
        gains=tuple(physical if calibration is None else calibration for physical,calibration in zip(self.gains,measured))
        for physical,used in zip(self.gains,gains):
            if not math.isfinite(used) or used>physical or used < -self.insertion_db or (physical==0 and used!=0):
                raise ValueError('SOA compiler gain must lie within loaded physical limits on a populated arm.')
        return gains

    @property
    def sites(self):
        return 128*sum(gain>0 for gain in self.gains)


def gross_gain(g0, energy_pj, esat_pj):
    return 1+(g0-1)/(1+energy_pj/esat_pj)


def added_photons(pre_transmission, gain, post_transmission, nsp):
    """Symmetric-order added variance per sampled mode for loss, SOA, loss."""
    return (.5*(1-pre_transmission)*gain*post_transmission +
            (nsp-.5)*(gain-1)*post_transmission + .5*(1-post_transmission))


def signal_profile(soa, signal_amplitude, guide_power, n_visits):
    """Fixed pulse-bank correction for a representative signal's 65 loaded returns.

    The DFG partial is proportional to weight times conjugated signal at its visit.
    The inverse conjugate of the known signal prefix calibrates each stored weight.
    """
    if not soa.initial_signal_reference_pj:
        return np.ones(n_visits,complex)
    if not soa.signal_net_db:
        raise ValueError('A signal loading profile requires a populated signal amplifier.')
    energy=soa.initial_signal_reference_pj
    small=10**(soa.signal_net_db/10)
    programmed=10**(soa.programmed[0]/10)
    transmission=10**(-soa.insertion_db/10)
    g0=small/transmission
    correction=np.ones(n_visits,complex)
    for t in range(1,n_visits):
        loaded=gross_gain(g0,energy,soa.esat_pj)
        phase=-.5*soa.linewidth_enhancement*math.log(loaded/g0)
        ratio=math.sqrt(loaded*transmission/programmed)*np.exp(1j*phase)
        correction[t]=correction[t-1]/ratio.conjugate()
        energy*=signal_amplitude**2*guide_power*loaded*transmission/programmed
    return correction


def internal_ase(gain, nsp, loss_db):
    """Extra emitted photons needed to overcome passive loss distributed through the gain medium."""
    if not loss_db:
        return 0.
    # For net log gain q and passive loss a, integrate nsp*(q+a)*exp[q*(1-z)] over unit length.
    q=np.log(gain)
    ratio=np.divide(np.expm1(q),q,out=np.ones_like(q),where=q!=0.)
    return nsp*math.log(10)*loss_db/10*ratio


def budget_routes(optical,route,soa):
    opt = dict(optical)
    if opt.get('native_route_scenario') or opt.get('error_through_release'):
        raise ValueError('Select the full trainable native return through the supplement route field.')
    cfg,_ = replay.configuration(opt)
    spec=ROUTES[route]
    budget=return_loss_budget(cfg.rf_mm,cfg.length_mm,cfg.ng_signal,cfg.ng_partial,
             prior_extra_native_db=cfg.extra_native_return_db,prior_extra_signal_db=cfg.extra_signal_return_db,
             prior_extra_partial_db=cfg.extra_partial_return_db,**spec)
    opt.update(budget['replay_overrides'])
    ng=spec.get('spool_ng',REFERENCE_NG)
    occupied=[soa.equivalent_flight_mm*REFERENCE_NG/ng if db else 0. for db in soa.gains]
    rem={k:budget['native_spool_mm'][k]-used for k,used in zip(MODES,occupied)}
    if min(rem.values())<0:
        raise ValueError('Native gain site exceeds the 200 ps lap flight budget.')
    credit=[length*spec['spool_db_cm']/10 for length in occupied]
    budget.update(remaining_spool_mm=rem,displaced_spool_mm=dict(zip(MODES,occupied)),
                  spool_credit_db_per_active_lap=dict(zip(MODES,credit)))
    return opt,budget,credit


def active_array(soa,credit):
    class WithSOA(replay.Array):
        def __init__(self,config,weights,seed,**kw):
            c=dict(config)
            for arm,key in enumerate(('lap_db','idler_db')):
                c[key]-=soa.programmed[arm]+credit[arm]
            super().__init__(c,weights,seed,**kw)
            if soa.initial_signal_reference_pj:
                adjustment=signal_profile(soa,self.ds,self.guide_power[0],self.passes)
                self.pumps*=adjustment[:,None,None]
                before=float(np.max(np.abs(self.pumps)))
                self.rec.update(peak_compiled_pump_field_before_trim=before,
                      programmed_matrix_cold_peak_pump_w=(before*10**(self.settings.mask_db/20))**2/(self.slope*(1000/self.c['pitch'])),
                      fixed_signal_profile_multiplier_db=(20*np.log10(abs(adjustment))).tolist(),
                      fixed_signal_profile_phase_rad=np.unwrap(np.angle(adjustment)).tolist())
                self.total_launch_optical_pj=float(np.sum(abs(self.pumps)**2)/(self.FS*self.slope))
            self.coupling=10**(-soa.insertion_db/20)  # power transmission of each of two equal interfaces
            self.rec['local_gain_diagnostics']=[dict(count=0,sum_input_pj=0.,max_input_pj=0.,
                    min_compression_db=0.,sum_loaded_net_db=0.,sum_ase_photons_per_mode=0.,
                    max_gross_stimulated_pj=0.,sum_gross_stimulated_pj=0.,
                    sum_energy_per_visit_pj=[0.]*(self.passes-1)) for _ in MODES]

        def flow(self,x,ret,mean,rng,training=False):
            self.gain_return_calls=0
            output=super().flow(x,ret,mean,rng,training)
            if self.gain_return_calls!=2*self.passes or not self.final_return:
                raise RuntimeError('SOA ports require two returns per visit and a passive final release.')
            return output

        def passive_return(self,field,arm,amplitude,training):
            turn,expected_arm=divmod(self.gain_return_calls,2)
            if arm!=expected_arm:
                raise RuntimeError('Native return order changed.')
            self.gain_return_calls+=1
            net_db=soa.gains[arm]
            if not net_db or turn==self.passes-1:
                return super().passive_return(field,arm,amplitude,training)
            net=10**(net_db/10)
            g0=net/self.coupling**2
            programmed=10**(soa.programmed[arm]/10)
            passive=amplitude**2/programmed
            pre=passive*self.coupling
            energies=np.sum(field.real**2+field.imag**2,axis=-1,keepdims=True)
            energies*=pre*replay.HPJ*self.bright/(self.FS*self.norm**2)
            gain=gross_gain(g0,energies,soa.esat_pj)
            rel=gain/g0
            field*=amplitude*np.sqrt(rel*net/programmed)
            if soa.linewidth_enhancement:
                field*=np.exp(-.5j*soa.linewidth_enhancement*np.log(rel))
            if not training:
                diag=self.rec['local_gain_diagnostics'][arm]
                diag['count']+=energies.size
                diag['sum_input_pj']+=float(energies.sum())
                diag['sum_energy_per_visit_pj'][turn]+=float(energies.sum())
                diag['max_input_pj']=max(diag['max_input_pj'],float(energies.max()))
                stim=energies*(gain-1)
                diag['max_gross_stimulated_pj']=max(diag['max_gross_stimulated_pj'],float(stim.max()))
                diag['sum_gross_stimulated_pj']+=float(stim.sum())
                compression=10*np.log10(rel)
                diag['min_compression_db']=min(diag['min_compression_db'],float(compression.min()))
                diag['sum_loaded_net_db']+=float((compression+net_db).sum())
                internal=internal_ase(gain,soa.nsp,soa.internal_loss_db)
                diag['sum_ase_photons_per_mode']+=float(((soa.nsp*(gain-1)+internal)*self.coupling).sum())
                photons=added_photons(pre*self.guide_power[arm],gain,self.coupling,soa.nsp)+internal*self.coupling
                field+=self.norm*np.sqrt(2*photons)*replay.half_vacuum(self.branch_rng,field.shape,self.FS,self.bright)
            return field
    return WithSOA


def result_area(document,soa,budget):
    layout=area.area_for_record(document)
    result={}
    archive=area._archive()
    for name,case in layout['cases'].items():
        independent=name=='individual_native_spools'
        sites=dict(case['sites_mm2'])
        for arm,site in zip(MODES,('input_return_delays','partial_return_delays')):
            remaining=budget['remaining_spool_mm'][arm]
            sites[site]=128*archive.bundle_area(remaining,1) if independent else archive.bundle_area(remaining,128)
        sites['native_SOA_sites']=.75*soa.sites
        result[name]=dict(occupied_mm2=math.fsum(sites.values()),baseline_mm2=case['occupied_mm2'],
                          soa_site_mm2=sites['native_SOA_sites'])
    return result


def run(case):
    soa=SOA(**case.get('soa',{}))
    optical,budget,credit=budget_routes(case['optical'],case['route'],soa)
    amplitude=case.get('signal_amplitude',1.)
    if not math.isfinite(amplitude) or amplitude<=0:
        raise ValueError('A vector amplitude stress must be finite and positive.')
    base_run=replay.tile.wave.run
    def fixed_mask_amplitude(options):
        options.amplitude=amplitude
        return base_run(options)
    with patch.object(replay,'Array',active_array(soa,credit)), patch.object(replay.tile.wave,'run',fixed_mask_amplitude):
        document=replay.run(optical)
    for stage in document['stages']:
        raw=stage['raw_meter']
        raw['soa_bias_mw']=soa.sites*soa.bias_mw
        raw['rf_bias_mw']=raw.get('rf_bias_mw',0.)+raw['soa_bias_mw']
        for diag,db in zip(raw['local_gain_diagnostics'],soa.gains):
            count=diag['count']
            if count!=65*128*document['settings']['calls']*(db>0):
                raise RuntimeError('Unexpected number of amplified physical site visits.')
            if count:
                bias_per_active_opportunity_pj=soa.bias_mw*document['issue_ns']/65
                diag.update(mean_input_pj=diag['sum_input_pj']/count,
                            mean_net_chip_stimulated_fraction_of_DC=diag['sum_gross_stimulated_pj']/count/bias_per_active_opportunity_pj,
                            mean_gross_stimulated_pj=diag['sum_gross_stimulated_pj']/count,
                            mean_loaded_net_db=diag['sum_loaded_net_db']/count,
                            mean_added_ase_photons_per_mode=diag['sum_ase_photons_per_mode']/count)
    document=reprice_document(document)
    cfg,_=replay.configuration(optical)
    isolation=min(document['rf_driver']['conservative_plateau_isolation_db'],document['rf_driver']['partial_release_isolation_db'])
    small_signal={}
    for arm,(mode,alpha) in enumerate(zip(MODES,(cfg.signal_loss,cfg.partial_loss))):
        lap_db=(soa.gains[arm]-budget['configured_native_return_db_excluding_guide'][mode]+credit[arm]
                -alpha*cfg.length_mm/10)
        small_signal[mode]=dict(intervisit_native_power_gain_db=lap_db,
                  closed_window_power_gain_before_reset_db=65*lap_db,
                  isolated_native_feedback_margin_db=isolation-65*lap_db)
    document['native_gain']=dict(parameters=asdict(soa),route=case['route'],budget=budget,sites=soa.sites,
                   continuous_bias_w=soa.sites*soa.bias_mw/1000,signal_amplitude=amplitude,active_laps=65,final_release='passive',
                   area=result_area(document,soa,budget),small_signal_return=small_signal)
    return document


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    case=json.loads(args.config.read_text())
    try:
        if case.get('study')=='coherent-tap':
            raise ValueError('The coherent tap requires tap_soa.py to propagate the bypass and terminated port.')
        result=run(case)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        result=dict(status='rejected',reason=str(exc),input=case)
    tmp=args.out.with_suffix('.part')
    tmp.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    tmp.replace(args.out)


if __name__=='__main__':
    main()
