"""Phase-insensitive optical output gain from complementary degenerate PPLN arms."""
from copy import deepcopy
from dataclasses import dataclass,asdict,replace
import math
import numpy as np
from physical import UnfilteredPump,SerialPump,site_prices,delay_area,V_MM_PER_PS

@dataclass(frozen=True)
class Hybrid:
    split_power:float=.5
    receive_power:float=.5
    coupler_db:float=.22
    phase_rms:float=.008
    arm_delay_fs:float=5.
    antiphase_error_rad:float=.006
    one_pump_in_series:bool=True

class HybridGain:
    def __init__(self,c,seed,opa,chain,hybrid,fs):
        self.hy=hybrid;self.c=c;self.m=c.modes;self.fs=fs
        # Neither arm contains an empty frequency subband. The auxiliary
        # spatial input of the two couplers supplies the independent vacuum.
        o=replace(opa,scheme='phase-preserving',prefilter_kind='none')
        conf=replace(c,modes=2*c.modes,parallel=1,route='block',common_bus='none',samples_per_tooth=fs/c.teeth,
                     min_samples=fs,pack_vectors=1,temporal_rotor=False)
        self.chain=chain if hybrid.one_pump_in_series else None
        self.sim=SerialPump(conf,seed,opa=o,chain=self.chain) if self.chain else UnfilteredPump(conf,seed,opa=o)
        if self.sim.fs!=fs:raise ValueError('The native and gain-arm frequency grids disagree.')
        for cell in getattr(self.sim,'cells',[self.sim]):
            cell.mix=np.exp(-2j*np.pi*np.arange(3*fs)*cell.mid/fs)
        self.f=self.sim.f;self.advance=self.sim.advance;self.out_filter=self.sim.out_filter
        self.pump_ledger=self.sim.ledger
        self.rng=np.random.default_rng(seed+7823)
        self.a=np.sqrt(hybrid.split_power);self.b=np.sqrt(1-hybrid.split_power)
        self.z=np.sqrt(hybrid.receive_power);self.w=np.sqrt(1-hybrid.receive_power)
        self.at=10**(-hybrid.coupler_db/20)
    def amplify(self,x,state,rng):
        s=self.sim;h=self.hy;noise=self.c.noise and self.c.vacuum
        def vac():
            return np.sqrt(self.fs/(4*self.c.bright))*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
        phi=h.antiphase_error_rad+self.rng.normal(0,h.phase_rms,(*x.shape[:-1],1))
        rot=1j*np.exp(1j*phi)
        delay=h.arm_delay_fs*self.c.spacing_ghz*1e-6
        disp=np.exp(-2j*np.pi*(self.f-s.mid)*delay)
        def split(v,portvac):
            z=self.at*x
            if portvac:z=z+np.sqrt(1-self.at**2)*vac()
            a=self.a*z+self.b*v;b=rot*self.advance(self.b*z-self.a*v,disp)
            return np.stack([a,b],axis=2).reshape(len(x),2*self.m,-1)
        def combine(v):
            v=v.reshape(len(x),self.m,2,-1)
            return self.at*(self.z*v[:,:,0]-1j*self.w*v[:,:,1])
        if noise:
            # The gain estimate uses identical pump and arm jitter before
            # the vacuum enters. Only the noisy physical pass advances state.
            before=s.res,deepcopy(s.rng_opa.bit_generator.state),s.opacalls,len(s.ledger)
            y,clean,_,cost,ase=s.amplify(split(0.,False),state,rng)
            clean=combine(clean)
            s.res,s.rng_opa.bit_generator.state,s.opacalls,j=before;del s.ledger[j:]
            y,_,state,cost,ase=s.amplify(split(vac(),True),state,rng)
            y=combine(y)+self.advance(vac()*np.sqrt(1-self.at**2),self.out_filter)
        else:
            y,clean,state,cost,ase=s.amplify(split(0.,False),state,rng)
            y=combine(y);clean=combine(clean)
        return y,clean,state,cost,ase

def supplementary_area(c,o,ch,h,existing):
    p=site_prices();m=c.modes
    # Replace the one-restorer-per-rail delta already included in the main
    # IQ budget with a physically dimensioned two-arm gain macro.
    chain=ch if h.one_pump_in_series else None
    lens=[o.length_mm,o.length_mm*(chain.length_ratio if chain else 1.)];groups=m if chain else 2*m
    out=dict(removed_SOA=-m*p['gain_die'],guides=m*sum(lens)*p['ppln']/5.,input_output_hybrids=2*m*(p['local_couplers']+.06),
         high_add_drop=4*m*p['triplexer'],pump_landings_and_access=groups*(.0762+.12)+.75*(.1+.127*(2*groups-1)),
         low_and_high_guide_access=(4*m+groups)*.132)
    if chain:
        out['low_delay_spirals']=m*sum(delay_area(sum(lens)-L+chain.link_mm,1) for L in lens)
        out['high_links']=m*chain.link_mm*.11
    flight=(sum(lens)+chain.link_mm+2.4 if chain else max(lens)+2.4)/V_MM_PER_PS
    return dict(additional_mm2=sum(out.values())-sum(existing['extra_occupied_mm2'].values()),full_gain_area_delta=out,
                pump_onchip_flight_ps=flight,pump_groups=groups,spatial_restoring_guides=2*m,
                physical_two_by_two_hybrids=2*m,passive_filter_ports=m)
