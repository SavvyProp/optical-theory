"""Straight bidirectional Fabry–Pérot register for independent DFG blocks.

Every half flight maps the two low modes to themselves through one coated
mirror. The PPLN sits at the optical midpoint. Even and odd visits interchange
the two directional high-band masks reserved for each physical guide. Native
vectors launched at either end return to their original end after even V.
"""
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'intermodal'))
from guide import mode,shape
from stationary_returns import CENT,C,dispersion

def stack(lam,kx,nin,pairs,pol):
    # The evanescent high-angle tail in the outer half-space is treated
    # by a positive imaginary longitudinal wavevector. Optical admittance
    # is either the TE or TM plane-wave admittance inside each coating layer.
    k=2*np.pi/lam;wave=lambda n:np.sqrt((n*k)**2-kx**2+0j)/k
    adm=lambda n:wave(n) if pol=='TE' else n*n/wave(n)
    # Starting from the substrate, recurse through a low/high quarter-wave
    # pair into the incident ridge. Only propagating incident rays are used.
    Y=adm(1.45)
    for rep in range(pairs):
        for n in (1.45,2.08):
            a=adm(n);phi=k*wave(n)*(1.54/(4*n));co=np.cos(phi);sn=np.sin(phi);Y=(1j*a*sn+co*Y)/(co+1j*sn*Y/a)
    a=adm(nin);return (a-Y)/(a+Y)

def modal_reflection(lam,w,h,e,m,pairs,pol,tilt=0.):
    v=mode(lam,w,h,e,m)
    if v is None:raise ValueError('Unguided facet point.')
    t=(np.arange(4096)-2048)*.025;psi=shape(t,v[0],m%2);kx=np.fft.fftfreq(len(t),.025)*2*np.pi
    A=np.fft.fft(psi);P=abs(A)**2;ni=v[1][0];good=abs(kx)<.985*ni*2*np.pi/lam
    r=np.zeros_like(A);r[good]=stack(lam,kx[good],ni,pairs,pol)
    bounced=np.fft.ifft(A*r)*np.exp(2j*ni*(2*np.pi/lam)*t*np.sin(tilt));return np.vdot(psi,bounced)/np.vdot(psi,psi)

def run(src):
    a=next(v for l in open(HERE/(src+'.jsonl')) if 'result' in (v:=json.loads(l)));q=a['physical_return'];g=a['geometry'];c=a['result']['config'];d=a['coupon'];B=g['physical_guides'];bi=c['banks'];F=c['native_lines'];V=g['visits_per_guide'];half=(F-1)*c['pitch']/2000;wide=max(q['width_segments'],key=lambda v:v['width_um']);w=wide['width_um'];h=q['thickness_um'];e=wide['etch_um'];s=q['signal_mode'];i=q['idler_mode']
    keys=('nonlinear_guides','common_delay_register','common_timed_exchange','group_and_carrier_phase_trim','pump_add_drop_structures','hybrid_two_mode_transitions','active_group_delay_reset_cells','return_shape_transitions','etch_level_transitions');sites=g['sites'];outside=sum(v for n,v in sites.items() if n not in keys)
    # Each side of the centered nonlinear guide has half the native coupon
    # and half the return itinerary. A gate at each end serves an overlapping
    # stream approaching from inside or a fresh packet entering from outside.
    # Fixed single-ended device footprints set the actual occupied row pitch.
    # Include replacement/addition of a second end gate and high-band
    # direction/monitor access. Breakout and signal-gain cells stay external
    # to the rectangular rows. Case with 0.35-mm pitch is conservative.
    L=q['physical_total_mm'];gate=c['gate_length'];extra=gate;Lnew=L+extra
    ngs=[dispersion(v['width_um'],h,v['etch_um'],half)[0] for v in q['width_segments']];G=np.stack([v['length_mm']*n for v,n in zip(q['width_segments'],ngs)]).sum(axis=0);mat=np.array(ngs[:2]).T
    if len(ngs)!=2:raise ValueError('Facet delay adapter currently uses exactly two adjustable passive widths.')
    rows=[]
    for pairs in (8,12,16):
      for pol in ('TE','TM'):
       for tilt in (0.,.001):
        fs=np.r_[0.,-.04,.04,np.linspace(-5.2*half,5.2*half,25)];r=np.array([[modal_reflection(299.792458/(CENT+f),w,h,e,m,pairs,pol,tilt) for f in fs] for m in (0,1)])
        # Magnitude of reflection group delay must be allocated in the optical
        # flight. The four layers begin high/low from the ridge. The characteristic
        # matrix above uses the positive-frequency optics convention.
        gd=-np.angle(r[:,2]/r[:,1])/(2*np.pi*.08)
        ls=np.linalg.solve(mat,G-2.2*extra-C*gd)
        if min(ls)<=0:continue
        length=d['length_mm']+q['auxiliary_mm']+extra+ls.sum();native=abs(fs)<=half+1e-12
        loss=-20*np.log10(abs(r));dph=np.angle(r/r[:,:1])+2*np.pi*gd[:,None]*fs
        rows.append(dict(pairs=pairs,plane_wave_polarization=pol,facet_normal_error_rad=tilt,native_worst_reflection_db=np.max(loss[:,native],axis=1).tolist(),exterior_worst_reflection_db=np.max(loss,axis=1).tolist(),
          mirror_group_delay_ps=gd.tolist(),corrected_straight_passive_lengths_mm=ls.tolist(),half_roundtrip_physical_length_mm=float(length),max_native_reflection_phase_residual_rad=np.max(abs(dph[:,native]),axis=1).tolist(),
          raw_idler_reflection_phase_residual_rad=np.max(abs(dph),axis=1).tolist(),native_mixer_to_mixer_clock_ps=c['clock_ps'],signal_minus_idler_per_visit_ps=1000/c['pitch']/c.get('walk_bins',F),
          packed_area_for_straight_row_pitch_mm={str(p):float(outside+B*(length+.15)*p+2*B*.09) for p in (.25,.3,.35)},
          footprint_scope='Complete straight rows including two mirrors, end gates and active access, plus remaining split/combine/restore cells. Coated opposing facets need local high-band side add/drop.',
          full_optical_width_of_chip_mm=float(length+.15),total_source_pump_ports=2*c['banks']**2*c['local_lanes'],physical_end_mirrors=2*B,physical_end_gates=2*B,earlier_ring_gates=B,
          end_gate_windows_per_vector=2*c['banks']**2*c['local_lanes'],native_F=F,MAC_per_active_physical_transit=g['MAC_per_guide_transit']))
    return dict(source=src,N=g['n'],V=V,even_visit_count_returns_to_origin=V%2==0,area_reference_mm2=g['area_mm2'],physical_guides=B,fixed_outer_parts_mm2=outside,entrance_facet_width_um=w,
        nominal_mechanism='Coated straight cavity with equalized two-sided clocking. The high masks and input banks exchange laboratory directions on odd visits, retaining the assigned logical matrix and native mode.',rows=rows)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--sources',nargs='+',required=True);a=ap.parse_args();f=HERE/'facet-register-geometries.jsonl';seen={v['source'] for l in f.open() for v in [json.loads(l)]} if f.exists() else set()
    for s in a.sources:
        if s in seen:continue
        v=run(s);f.open('a').write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n');print(s,[(r['pairs'],r['plane_wave_polarization'],r['native_worst_reflection_db'],r['packed_area_for_straight_row_pitch_mm']) for r in v['rows'] if r['pairs']==12 and r['facet_normal_error_rad']==0],flush=True)
