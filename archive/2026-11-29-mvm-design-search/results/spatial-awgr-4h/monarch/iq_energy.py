"""Price the actual programmed spectral fields under direct synthesis and passive flatten/carve.

Rejected lines are counted separately for private per-mask carrier powers, a common
whole-grid carrier bank with independent slot intensity control, and a single flat
power reference. Stored pump fields use the physical source-to-ring input coupler.
The fixed image pump is one tone and is priced separately by the nonlinear replay.
"""
import numpy as np


def ledger(o):
    c=o.c;F=o.fs;mask=np.array(o.pumps);R=c['reads'];r=c['coupler'];alpha=o.refamp
    mu=np.asarray(o.mean);spec=np.fft.fft(mask,axis=-1)/F;enable=abs(spec)>max(1e-12,abs(spec).max()*1e-9);power=[]
    axis=np.rint(o.axis).astype(int);addr=set()
    for q in range(o.m):addr.update((o.offsets[q]+axis[enable[:,q].any(axis=0)]).tolist())
    width=len(addr);unit=o.slope*.25;couple=np.sqrt(1-r*r) if R>1 else 1.
    for drive in (mask/couple,(mask-alpha*mu)/couple):
        z=np.fft.fft(drive,axis=-1)/F;intensity=abs(z)**2;peak=np.max(intensity,axis=-1)
        power.append(dict(matched_source_pJ=float(intensity.sum()/unit),flat_private_pJ=float((peak*enable.sum(axis=-1)).sum()/unit),
            flat_whole_grid_pJ=float(peak.sum()*width/unit),flat_common_power_pJ=float(peak.size*peak.max()*width/unit),
            peak_drive_W=float(abs(drive).max()**2/(o.slope*(1000/c['pitch']))),fraction_outside_mask=float(intensity[~enable].sum()/max(1e-30,intensity.sum()))))
    nfill=min(R,c.get('reservoir_interleave',1));am={key:(nfill*power[0][key]+(R-nfill)*power[1][key])/R for key in ['matched_source_pJ','flat_private_pJ','flat_whole_grid_pJ','flat_common_power_pJ']}
    return dict(cold=power[0],hot=power[1],average=am,site_slot_count=int(mask.shape[0]*mask.shape[1]),complex_written=int(enable.sum()),
        max_nonzero_per_mask=int(enable.sum(axis=-1).max()),global_address_count=width,global_span_bins=int(max(addr)-min(addr)),global_span_THz=(max(addr)-min(addr))*c['pitch']/1000,
        source_wall_efficiency=.25,insertion_loss_assumed_db=0.,cold_fills=nfill,reads=R)
