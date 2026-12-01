"""A dual-mode local return shares waveguide length and uses its modal group delay.

Only during a block exchange are the two low modes separated. Their modal
roles swap on alternating stationary sites, producing opposite Fourier delays
without returning the signal nearly a full period early at each group boundary.
"""
from dataclasses import asdict,replace
from functools import lru_cache
import json,math,sys
from weak import HERE
from fixed import reference
sys.path.insert(0,str(HERE))
from audit import floorplan
from pacer import case
INTER=HERE.parent/'intermodal'
sys.path.insert(0,str(INTER))
from guide import mode

@lru_cache(maxsize=32)
def geometry(m,k,p,slot,pitch,dualtree=False):
    c=reference(m,k,p,route='serpentine',paired_return=True,common_bus='both' if dualtree else 'none',
                dual_mode_tree=dualtree,slot_ps=slot,spacing_ghz=pitch)
    z=floorplan(asdict(c));available=z['available_dual_delay_length_mm']
    if not z['positive_flight'] or available<=0:raise ValueError('No positive return flight')
    dt=p/k*(1000/pitch);C=.299792458
    ll=.154e1;nu=299.792458/ll;step=.08
    options=[]
    for line in (INTER/'geometries.jsonl').open():
        a=json.loads(line);ng=[a['ng_signal'],a['ng_idler']];dn=ng[0]-ng[1]
        if abs(dn)<1e-8:continue
        length=C*dt/abs(dn)
        if length>available or abs(dn)>.4:continue
        # Reject near-cutoff pathological gradients where possible. Device
        # mode propagation in this auxiliary segment may differ from PPLN.
        if a['width_um']<.7:continue
        options.append((length,ng,dn,a))
    if not options:raise ValueError('No available static dual-mode differential delay in geometry scan')
    # Prefer a high fraction of the reserved flight and a useful decay away
    # from cutoff. Inspect candidates on the full native frequency span.
    options.sort(key=lambda z:abs(z[0]-.80*available))
    scored=[]
    for length,ng,dn,a in options[:60]:
        shape=[a[x] for x in ('width_um','height_um','etch_um')]
        def beta(f,midx):
            lam=299.792458/f;v=mode(lam,*shape,midx)
            return None if v is None else 2*math.pi*v[0][0]/(lam/1000)
        b2=[];res=[];ok=True
        for mod in (0,1):
            fm,f0,fp=(beta(nu+q*step,mod) for q in (-1,0,1))
            if None in (fm,f0,fp):ok=False;break
            second=(fp-2*f0+fm)/(2*math.pi*step)**2*length
            deriv=(fp-fm)/(2*step);err=0.
            for j in range(9):
                df=(j/8.-.5)*(k-1)*pitch/1000.;b=beta(nu+df,mod)
                if b is None:ok=False;break
                err=max(err,abs((b-f0-deriv*df)*length-.5*(2*math.pi*df)**2*second))
            if not ok:break
            b2.append(second);res.append(err)
        if not ok:continue
        # Choose signal on the slower group-index mode at even sites.
        slow=0 if dn>0 else 1
        result=dict(width_um=shape[0],height_um=shape[1],etch_um=shape[2],mode_indices_native=ng,
                    differential_segment_mm=length,available_mm=available,required_delay_ps=dt,
                    group_delay_from_calculated_indices_ps=abs(dn)*length/C,
                    even_signal_mode=slow,even_idler_mode=1-slow,
                    signal_gdd_ps2=b2[slow],idler_gdd_ps2=b2[1-slow],peak_unmodeled_cubic_phase_rad_per_lap=max(res),
                    delta_ng=abs(dn),source='same scalar effective-index approximations as intermodal/guide.py; this is a passive return geometry')
        scored.append((max(res)+.04*max(abs(x) for x in b2),result))
    if not scored:raise ValueError('No stable two-mode passive waveguide across native spectrum')
    return min(scored,key=lambda x:x[0])[1]

def plans():
    points=[]
    for m,k,p,slot in [(2,32,4,160.),(2,64,4,152.),(2,128,8,168.),(4,64,4,160.),(4,128,8,180.)]:
        try:g=geometry(m,k,p,slot,25.)
        except ValueError as err:points.append(dict(dim=[m,k,p],failed=str(err)));continue
        cd=reference(m,k,p,route='serpentine',paired_return=True,common_bus='none',slot_ps=slot,
            signal_gdd_ps2=g['signal_gdd_ps2'],idler_gdd_ps2=g['idler_gdd_ps2'],swap_mode_gdd=True,
            port_db=1.4,lap_db=.14,idler_lap_db=.16,exchange_db=.60,exchange_idler_db=.50,
            return_mode_xt_db=46.,return_mode_jitter_rad=.0005,model_fit='block',fit_target_db=.20,
            gain_db=25.7,trim_db=.20,fit_strength=.82,walk_ps=.15,slices=3,samples_per_tooth=6)
        z=floorplan(asdict(cd))
        points.append(dict(dim=[m,k,p],cell_plan_mm2=z['nominal_occupied_optical_mm2'],geometry=g,config=asdict(cd)))
    return points
if __name__=='__main__':
    res=plans();(HERE/'paired-return-geometries.json').write_text(json.dumps(res,indent=1)+'\n')
    for a in res:
        print(a['dim'],a.get('failed',''),a.get('cell_plan_mm2'),a.get('geometry',{}).get('signal_gdd_ps2'),a.get('geometry',{}).get('peak_unmodeled_cubic_phase_rad_per_lap'))
