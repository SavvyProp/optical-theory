"""Tooth-constrained 256-coordinate full-output SFG circuits with finite optical readout.

The two-lane circular circuit encodes two Fourier masks on alternate pump teeth.
The four raw idler modes per output are measured in a normalized registered LO
superposition. Other modes still supply shot noise. All three families support
finite-window stored-idler accumulation, data return, partial optical fan-in,
and signed regeneration. Circuit loss and loaded useful slope are hypotheses.
"""
from functools import lru_cache
from math import sqrt

import numpy as np

from hankel_fourier_sum import compile_slots
from optimization_workload import dense_case
from pump_reuse import empty_idler_mix
from search_circulant import tile_pumps
from search_hankel import DESIGN, _idler_tolerance, db_power, mask_schedule, masked_sources
from sfg_system import COUPLING, mix

FAMILIES = ("ordinary", "circular", "dual")


def spectrum(c):
    size,n = c.get("size",256),c["width"]
    native = c.get("pitch_ghz",25.)
    lanes = 2 if c["kind"]=="dual" else 1
    pitch = native/lanes
    if c["kind"]=="ordinary":
        local,union,raw = 2*n-1,size+n-1,3*n-2
    else:
        local,union,raw = lanes*n,lanes*size,lanes*(2*n-1)
    if c.get('charge'):
        union=local  # separate strip receivers accept the translated idlers
    return dict(local_teeth=local,source_teeth=union,local_span_thz=(local-1)*pitch/1000,
                source_span_thz=(union-1)*pitch/1000,pump_pitch_ghz=pitch,data_pitch_ghz=native,
                raw_idler_teeth=raw,raw_idler_span_thz=(raw-1)*pitch/1000,packet_ps=1000/pitch,
                selected_idler_bins=n if c["kind"]=="ordinary" else raw)


def propose(rng,parent=None):
    axes = dict(kind=FAMILIES,width=(64,128,256),reuse=(8,16,32,64),stages=(1,2,4,8,16),
                carry=(1,4,8,16,32),slope=(1.,4.),read_rms=(.055,.06,.065,.07,.075,.08,.085,.09,.095),
                pump_scale=(.55,.75,.95,1.15,1.6,2.),lock=("pilot","passive"),charge=(False,True),
                hop_db=(.2,.2,.2,.5),clip=(3.,3.5),block_calibration=(False,False,True))
    c = dict(parent or {})
    for key in (axes if not c else [str(rng.choice(list(axes)))]):
        c[key]=rng.choice(axes[key]).item()
    c.setdefault("clip",3.)
    return dict(c,size=256,rate=1.,pitch_ghz=25.,input_headroom=sqrt(3))


@lru_cache(maxsize=4)
def signs(size):
    a,b=np.ones(1),np.ones(1)
    while len(a)<size:
        a,b=np.r_[a,b],np.r_[a,-b]
    return a,np.roll(a[::-1],19)


def setup(c):
    n,size=c['width'],c.get('size',256)
    lanes=2 if c['kind']=='dual' else 1
    sp=spectrum(c)
    conf=dict(c,size=size,mask_lanes=lanes,period_ps=sp['packet_ps'],section_loss_db=c.get('hop_db',.2),
              cyclic=c['kind']!='ordinary',raw_span_thz=sp['raw_idler_span_thz'])
    s=mask_schedule(conf)
    parts=s['parts']
    modes=2*lanes if conf['cyclic'] else 1
    parts['active_pump_controls']=2*sp['local_teeth']*s['guides']
    if conf.get('charge'):
        parts['common_pump_carrier_groups']=1
        parts['distinct_idler_strip_centers']=s['strips']
    if conf['cyclic']:
        rx=parts['balanced_receivers']
        parts['paired_lo_phase_settings']=(modes-1)*rx
        parts['paired_wdm_ports']=modes*rx
    l=s['path_transmission']*s['idler_suffix']
    nominal=2*s['strips']*s['guard_ratio']*np.mean(1/l)
    source=masked_sources(conf,s,nominal)
    return conf,s,source,nominal,sp


def programs(w,c):
    N,n=c['size'],c['width']
    lanes=c['mask_lanes']
    slots=n//(2*lanes)
    strips=N//n
    sx,sy=signs(N)
    w=w*sx*sy[:,None]
    bins=spectrum(c)['local_teeth']
    out=np.empty((strips,strips*slots,bins),complex)
    for col in range(strips):
        for row in range(strips):
            block=w[row*n:(row+1)*n,col*n:(col+1)*n]
            if c['cyclic']:
                kernels,rotations=tile_pumps(block)
                field=out[col,row*slots:(row+1)*slots]
                for lane in range(lanes):
                    advance=slots-1-np.arange(slots)
                    # Advancing the stored idler rotates odd physical bins by
                    # an extra known phase; write the opposite into that pump.
                    field[:,lane::lanes]=kernels[lane::lanes]*np.exp(-2j*np.pi*lane*advance/n)[:,None]
            else:
                masks,kernels=compile_slots(block[:,::-1])
                phases=np.exp(2j*np.pi*np.outer(np.arange(slots)+.5,np.arange(bins))/n)
                rotations=masks.conj()
                out[col,row*slots:(row+1)*slots]=kernels*phases
    return out,rotations


@lru_cache(maxsize=30)
def _filters(n,lanes,raw,samples,grid,step_ghz):
    bins=np.fft.fftfreq(grid,1/samples)
    def band(count):
        outside=np.maximum(-bins,bins-count+1)*step_ghz
        return .5+.5*np.cos(np.pi*np.clip((outside-400)/400,0,1))
    return band(lanes*(n-1)+1),band(raw)


def fields(w,x,c,s,src,sp,seed,refine=False,weak=False):
    n,N,lanes=c['width'],c['size'],c['mask_lanes']
    strips,carry=s['strips'],s['carry']
    g=c['reuse']
    slots=n//(2*lanes)
    pumps,rot=programs(w,c)
    if c.get("weight_bits"):
        from weight_precision import staged
        transmission=s['path_transmission']*s['idler_suffix']
        transmission=np.tile(transmission,pumps.shape[1]//len(transmission))
        pumps=staged(pumps,transmission,c['weight_bits'],c.get('quantizer','fixed'),2.)
    samples=(16 if refine else 8)*n*lanes
    shift=samples//n
    occupied=samples+(slots-1)*shift
    grid=(3 if refine else 2)*samples
    left=(grid-occupied)//2
    pulse=slice(left,left+occupied)
    times=np.arange(occupied)%samples
    data_filter,idler_filter=_filters(n,lanes,sp['raw_idler_teeth'],samples,grid,sp['pump_pitch_ghz'])
    frequencies=np.fft.fftfreq(grid,sp['packet_ps']*1e-12/samples)
    data_freq=frequencies-(n-1)*sp['data_pitch_ghz']*5e8
    idler_freq=frequencies-sp['raw_idler_span_thz']*5e11
    pstd,tstd=_idler_tolerance(c)
    rng=np.random.default_rng(seed)
    phase=rng.normal(0,np.deg2rad(1.),pumps.shape[:2])
    shape=(strips,s['banks_per_strip'],s['stages'])
    station_phase=rng.normal(0,np.deg2rad(pstd),shape)
    station_timing=rng.normal(0,tstd*1e-15,shape)
    data_return=np.exp(-2j*np.pi*data_freq*.5e-15)
    ramp=1 if c['cyclic'] else np.exp(-2j*np.pi*(n-1)/n)
    loss=s['path_transmission']*s['idler_suffix']
    scale=np.sqrt(src['a']/loss)/(sqrt(c['slope'])*COUPLING)
    nmode=2*lanes if c['cyclic'] else 1
    out=np.zeros((nmode,len(x),N),complex)
    charge_mode=c.get('charge',False)
    partial_energy=np.zeros((len(x),N))
    sx,sy=signs(N)
    pump_norm=0.
    for col in range(strips):
        base=np.zeros((len(x),samples),complex)
        base[:,lanes*np.arange(n)]=x[:,col*n:(col+1)*n]*sx[col*n:(col+1)*n]
        initial=np.zeros((len(x),grid),complex)
        initial[:,pulse]=(np.fft.ifft(base)*samples)[:,times]*sqrt(src['port_photons']*src['eta_in']/s['copies'])
        for k,program in enumerate(pumps[col]):
            visit=k%g
            if visit==0:
                data=initial.copy()
            if k%carry==0:
                idler=np.zeros_like(data)
            wave=(np.fft.ifft(program,n=samples)*samples)[times]
            pump_norm+=np.sum(abs(wave)**2)/(samples*loss[visit])
            pump=np.zeros(grid,complex)
            pump[pulse]=wave*scale[visit]*np.exp(1j*phase[col,k])
            active=sqrt(c['slope'])*COUPLING
            if weak:
                idler=idler+active*data*pump
                transmitted=data
            elif k%carry==0:
                transmitted,_,idler=empty_idler_mix(data,pump,active)
            else:
                ratio=sqrt(c['slope'])
                steps=12 if refine else 8
                while True:
                    try:
                        transmitted,idler=mix(data*ratio,pump*ratio,idler*ratio,steps)
                        break
                    except AssertionError:
                        if steps>=128:
                            raise
                        steps*=2
                transmitted=transmitted/ratio
                idler=idler/ratio
            if (k+1)%carry==0:
                advance=slots-1-k%slots
                start=left+advance*shift
                observed=np.fft.fft(idler[:,start:start+samples])/samples
                rows=slice(k//slots*n,(k//slots+1)*n)
                if charge_mode:
                    previous=out[:,:,rows].copy()
                if c['cyclic']:
                    for lane in range(lanes):
                        bins=observed[:,lane:sp['raw_idler_teeth']:lanes]
                        rotation=rot[-lanes+lane]
                        out[2*lane,:,rows]+=bins[:,:n]*rotation
                        out[2*lane+1,:,rows.start:rows.stop-1]-=bins[:,n:2*n-1]*rotation[:-1]
                else:
                    out[0,:,rows]+=observed[:,n-1:2*n-1]*ramp**advance*rot[-1]
                if charge_mode:
                    partial_energy[:,rows]+=nmode*np.sum(abs(out[:,:,rows]-previous)**2,axis=0)
            else:
                port=(col,(k//g)//s['packed_copies'],visit%s['stages'])
                hop=s['path_transmission'][visit+1]/s['path_transmission'][visit]
                tilt=np.exp(-2j*np.pi*idler_freq*station_timing[port])
                idler=np.fft.ifft(np.fft.fft(idler)*idler_filter*tilt)
                idler=np.roll(idler,-shift,axis=-1)*ramp*np.exp(1j*station_phase[port])*sqrt(hop*db_power(s['idler_hop_db']))
            if visit+1<g:
                transfer=data_filter
                if (visit+1)%s['stages']==0:
                    transfer=transfer*data_return
                hop=s['path_transmission'][visit+1]/s['path_transmission'][visit]
                data=sqrt(hop)*np.fft.ifft(np.fft.fft(transmitted)*transfer)
    groups=1 if charge_mode else s['groups']
    scaled=out*sqrt(src['eta_col']/(groups*src['signal']))
    z=scaled.sum(axis=0)*sy
    # Full four-mode signal shot noise. The dormant wrap tooth at the final
    # coordinate is included as an LO/reference port, hence a fixed norm.
    perp=np.maximum(0,nmode*(abs(scaled)**2).sum(axis=0)-abs(z)**2)
    if charge_mode:
        # Independent charge observations cannot interfere across exit slots.
        perp=partial_energy*src['eta_col']/src['signal']
    return z,perp,pump_norm


def read_field(z,perp,b,c,rng,phase=1.):
    signal=np.sqrt(b['signal'])*z*np.exp(-1j*np.deg2rad(phase))
    lo=np.sqrt(b['reference'])
    bg=b['signal']*perp
    if c.get('charge'):
        mean=(b['observations']*b['reference']+bg)/2
        beat=lo*signal.real
        mu_plus,mu_minus=mean+beat,mean-beat
    else:
        mu_plus=(abs(lo+signal)**2+bg)/2
        mu_minus=(abs(lo-signal)**2+bg)/2
    shape=(32,*signal.shape)
    delta=rng.poisson(mu_plus,size=shape)-rng.poisson(mu_minus,size=shape)
    return (delta+rng.normal(0,sqrt(b['variance']),shape))/(2*lo*sqrt(b['signal']))


def measured(z,perp,b,c,gain,rng,target):
    read=read_field(z,perp,b,c,rng)
    emitted=np.clip(gain*read+rng.normal(0,DESIGN.output_field_error,read.shape),-c['clip'],c['clip'])
    return float(np.mean((emitted-target)**2)),float(np.mean(target**2))


def _run(c,seed,count,vectors,check=False,stress=False):
    c,s,b,nominal,sp=setup(c)
    b['observations']=s['groups'] if c.get('charge') else 1
    n,N=c['width'],c['size']
    w,x=dense_case(14028,0,12 if c.get('block_calibration') else 3,N)
    z,cal_perp,_=fields(w,x,c,s,b,sp,seed)
    target=x@w.T
    real=(z*np.exp(-1j*np.deg2rad(1.))).real
    gain=np.sum(real*target)/np.sum(real**2)
    rotation=1.
    if c.get('block_calibration'):
        cal_rng=np.random.default_rng(9314+seed)
        iq=[read_field(z,cal_perp,b,c,cal_rng,phase)[:8].mean(axis=0) for phase in (0.,90.)]
        gain=np.ones(N);rotation=np.ones(N,complex)
        for left in range(0,N,16):
            block=slice(left,left+16)
            design=np.column_stack([q[:,block].ravel() for q in iq])
            weights=np.linalg.lstsq(design,target[:,block].ravel(),rcond=None)[0]
            gain[block]=np.linalg.norm(weights)
            rotation[block]=(weights[0]-1j*weights[1])/gain[left]
    if stress:
        rng=np.random.default_rng(2596)
        sx,sy=rng.choice([-1.,1.],(2,N))
        pattern=np.ones(N);pattern[:N//2-5]=-1
        cases={'in_range_code_2596':(sy[:,None]*(sx*pattern/sqrt(N))[None,:],sx[None,:]),
               'aligned':(np.full((N,N),1/sqrt(N)),np.ones((1,N)))}
    else:
        cases={str(i):dense_case(seed,i,vectors,N) for i in range(count)}
    rng=np.random.default_rng(seed+91)
    ratios=[]
    sse,total=0.,0.
    details={}
    for name,(w,x) in cases.items():
        target=x@w.T
        z,perp,weight=fields(w,x,c,s,b,sp,seed)
        err,truth=measured(z*rotation,perp,b,c,gain,rng,target)
        sse+=err;total+=truth
        ratios.append(weight/nominal)
        details[name]=dict(relative_rms=sqrt(err/truth),absolute_rms=sqrt(err),requested_max=float(abs(target).max()))
        if check and name=='0':
            fine,_,_=fields(w,x[:1],c,s,b,sp,seed,refine=True)
            details['grid_refinement']=float(np.linalg.norm(fine-z[:1])/np.linalg.norm(target[:1]))
            details['all_basis_max_abs_error']=carry_certificate(c['kind'],n,s['carry'])
    if stress:
        return details
    rails=b['rails_pj'].copy();rails['pump']*=max(ratios)
    if c.get('block_calibration'):
        rails['receiver_calibration']=sum(rails.values())*192/1e6
    fj=sum(rails.values())*1000/N**2
    return dict(architecture={'ordinary':'Full-output Hankel','circular':'Single circular SFG',
                              'dual':'Two interleaved circular SFG programs'}[c['kind']]+(' with local charge accumulation' if c.get('charge') else ''),
                universal=True,feasible=True,boundary='isolated',precision_basis='propagation',
                energy_fj_mac=fj,rms=sqrt(sse/total),guides=s['guides'],visits=s['visits'],
                rate_gvec_s=c['rate'],parts=s['parts'],rails_pj=rails,matrix_count=count,vectors_per_matrix=vectors,
                pump_teeth=sp['local_teeth'],spectral_teeth=sp['local_teeth'],
                pump_source_union_teeth=sp['source_teeth'],
                pump_span_per_guide_thz=sp['local_span_thz'],pump_source_union_span_thz=sp['source_span_thz'],
                raw_idler_bins=sp['raw_idler_teeth'],guarded_packet_ps=sp['packet_ps']*s['guard_ratio'],
                calibrated_gain=float(np.mean(gain)),panel=details,**sp)


def evaluate(config,seed):
    return _run(config,seed,1,2)


def validate(config,seed):
    return _run(config,seed,3,4,check=True)


def validate_full(config,seed):
    return _run(config,seed,8,12,check=True)


def challenge(config,seed):
    return _run(config,seed,1,1,stress=True)


@lru_cache(maxsize=12)
def carry_certificate(kind,n,carry):
    """Rebuild every matrix coefficient after physical, finite-window idler advances."""
    from search_circulant import certificate as single_circular_certificate
    from search_hankel import _weak_basis_certificate
    if kind=='ordinary':
        return _weak_basis_certificate(n,carry)
    if kind=='circular':
        return single_circular_certificate(n,carry)

    size=n
    slots=n//4
    if slots%carry:
        raise ValueError("Terminal groups must divide the encoded visits.")
    rng=np.random.default_rng(4961+n)
    w=rng.normal(size=(n,n))
    c=dict(kind='dual',size=size,width=n,mask_lanes=2,cyclic=True,pitch_ghz=25.)
    pump,rot=programs(w,c)
    samples=4*n
    shift=samples//n
    length=samples+(slots-1)*shift
    times=np.arange(length)%samples
    sx,sy=signs(n)
    transform=np.empty_like(w)
    waves=np.fft.ifft(pump[0],n=samples)*samples
    for first in range(0,n,16):
        j=np.arange(first,min(n,first+16))
        spectra=np.zeros((len(j),samples),complex)
        spectra[np.arange(len(j)),2*j]=sx[j]
        data=(np.fft.ifft(spectra)*samples)[:,times]
        measured=np.zeros((len(j),n),complex)
        for k in range(slots):
            if k%carry==0:
                idler=np.zeros_like(data)
            idler+=data*waves[k,times]
            if (k+1)%carry==0:
                start=(slots-1-k)*shift
                raw=np.fft.fft(idler[:,start:start+samples])/samples
                for p in (0,1):
                    bins=raw[:,p:4*n-2:2]
                    projected=bins[:,:n].copy()
                    projected[:,:-1]-=bins[:,n:]
                    measured+=projected*rot[-2+p]
            else:
                idler[:,:-shift]=idler[:,shift:]
                idler[:,-shift:]=0
        transform[:,j]=(measured.real*sy).T
    err=float(np.max(abs(transform-w)))
    if err>1e-10:
        raise ArithmeticError(f"Two-mask carry basis error {err:g}")
    return err


def main():
    import argparse
    import json
    from pathlib import Path
    from optimize_mvm import open_result,scalar
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-id",help="replay a saved configuration on eight dense matrices and structured inputs")
    parser.add_argument("--results",type=Path,default=Path("results/tooth-budget-5min"))
    parser.add_argument("--seed",type=int,default=7819063)
    parser.add_argument("--weight-bits",type=int)
    parser.add_argument("--quantizer",choices=("fixed","matrix","packet"),default="fixed")
    args=parser.parse_args()
    if args.trial_id is None:
        for kind in FAMILIES:
            for carry in (1,8,32):
                print(kind,carry,carry_certificate(kind,256,carry))
        return
    logs={path.with_name("trials.jsonl") for path in args.results.glob("*/trials.jsonl*")}
    for log in sorted(logs):
        with open_result(log) as data:
            for line in data:
                row=json.loads(line)
                if row.get("provider")!="capacity_hankel" or row.get("id")!=args.trial_id:
                    continue
                c=dict(row["config"])
                if args.weight_bits is not None:
                    c.update(weight_bits=args.weight_bits,quantizer=args.quantizer)
                record=dict(id=row["id"],config=c,seed=args.seed,result=validate_full(c,args.seed),
                            stress=challenge(c,args.seed))
                print(json.dumps(record,default=scalar,allow_nan=False,indent=2))
                return
    parser.error("No matching capacity_hankel trial in the specified results directory.")


if __name__=='__main__':
    main()
