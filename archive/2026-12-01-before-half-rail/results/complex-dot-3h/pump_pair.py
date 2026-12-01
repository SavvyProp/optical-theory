"""Two independent weight channels in a polarization-maintaining fiber loop."""
import numpy as np


class PumpPair:
    def __init__(self,section,group_centers,fs,periods,pitch):
        self.run=section.signal_reuse
        if len(group_centers)%(2*self.run):
            raise ValueError("Pair equal-time rows from two independent signal branches.")
        self.through=10**(-section.pair_insertion_db/20)
        leak=10**(-section.pair_extinction_db/20)
        self.cos=np.sqrt(1-leak**2);self.sin=1j*leak
        frequency=(np.fft.fftfreq(periods*fs)*fs+1)*pitch
        centers=group_centers.reshape(-1,2,self.run).mean(axis=1)
        self.phase=np.pi*section.pair_dgd_ps*(frequency-centers[...,None])
        self.phase_rms=section.pair_phase_rms

    def returned(self,spectrum,rng=None):
        p=spectrum.reshape(-1,2,self.run,spectrum.shape[-1])
        angle=self.phase
        if rng is not None and self.phase_rms:
            angle=angle+.5*rng.normal(0.,self.phase_rms,(*angle.shape[:-1],1))
        rotation=np.exp(1j*angle)
        first=rotation*p[:,0];second=rotation.conj()*p[:,1]
        result=np.empty_like(p)
        result[:,0]=self.cos*first+self.sin*second
        result[:,1]=self.sin*first+self.cos*second
        return self.through**2*result.reshape(spectrum.shape)


def resources(route,component,port,design):
    from routing_complex import CARDS
    for name,rec in (('low',route),('component',component)):
        matrices=rec['matrix_guides']
        rec['logical_weight_channels']=matrices
        rec['weight_loops']=matrices//2
        rec['pump_ports']-=matrices
        rec['pump_polarizations_per_weight_loop']=2
        rec['max_refill_tones_per_polarization']=port.teeth+design.signal_reuse*(port.teeth//design.rows)
        rec['four_edge_port_floor_mm2']=(.127*(rec['pump_ports']+2*port.rails)/4)**2
        # One PBS/rotator assembly per end of each dual-polarization loop.
        # Allow 0.6 mm length and 20 or 100 micrometres of routed width.
        delta=matrices*(.6*(.020 if name=='low' else .100)-CARDS[name]['landing_mm2'])
        rec['site_breakdown_mm2']['paired_pump_routing_minus_saved_landings']=delta
        rec['sites_mm2']+=delta
