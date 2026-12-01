"""An identical redundant frequency-comb code at every port gives a finite optical gate time to switch."""
from dataclasses import asdict,replace
import math
import numpy as np
from physical import Config,OPA,Chain,ObservedOPA,ObservedSerial,legalize,gate_schedule
from residence import charge
from ring import native_weights

def native_basis(sim,d,edge_ps,rotation=None):
    """Keep real orthogonal modes with least energy near the two transitions of the native word."""
    F=sim.k
    if not 1<d<=F:raise ValueError('Invalid number of independent real coordinates per physical comb.')
    mat=sim.logical_to_teeth[:F,:F] if sim.hermitian else np.eye(F)
    ns=8*F;time=(np.arange(ns)+.5)/ns
    modes=np.exp(2j*np.pi*np.outer(time,np.arange(F)))@mat
    w=np.clip((edge_ps/sim.T-np.minimum(time,1-time))/(1/ns),0.,1.)
    gram=(modes.conj().T@(modes*w[:,None])).real/ns
    vals,vec=np.linalg.eigh((gram+gram.T)/2)
    B=vec[:,:d] if d<F else np.eye(F)
    if rotation and rotation.startswith('raised-cosine-'):
        if not sim.hermitian:raise ValueError('Time-shifted real pulses require symmetric frequency pairs.')
        guard_slots=int(rotation.split('-')[-1]);slots=d+guard_slots
        if not d<=slots<=F:raise ValueError('Physical teeth must cover the data, dark slots and transition band.')
        freq=np.arange(F)-(F-1)/2;roll=F-slots
        if roll:
            u=np.clip((abs(freq)-(slots-F/2))/roll,0,1)
            weights=np.cos(np.pi*u/2)
        else:weights=np.ones(F)
        # Samples are real in the half-pump reference. Every spectral residue
        # modulo slots has the same squared response, giving orthogonal shifts.
        centers=(np.arange(d)+(1+guard_slots)/2)/slots
        raw=weights[:,None]*np.exp(-2j*np.pi*np.outer(freq,centers))/np.sqrt(slots)
        pre=mat.conj().T@raw
        if np.max(abs(pre.imag))>1e-10:raise ValueError('Raised cosine is inconsistent with the chosen paired-tooth map.')
        B=pre.real
        if np.linalg.norm(B.T@B-np.eye(d))>1e-8:raise ValueError('Fixed comb code loses independent coordinates.')
    elif rotation:
        if not sim.hermitian:raise ValueError('Cardinal pulse coordinates require the real paired-tooth code.')
        # Within the retained edge-concentrated subspace, choose the closest
        # orthogonal basis to d equal-time samples in the native aperture.
        if rotation not in ('cardinal','guard-cardinal'):raise ValueError('Unknown temporal basis.')
        guard=edge_ps/sim.T if rotation=='guard-cardinal' else 0.
        centers=guard+(1-2*guard)*(np.arange(d)+.5)/d
        V=np.exp(2j*np.pi*np.outer(centers,np.arange(F)-(F-1)/2))@mat@B
        if np.max(abs(V.imag))>1e-9:raise ValueError('Native basis is not real in the time aperture.')
        left,_,right=np.linalg.svd(V.real,full_matrices=False)
        B=B@(right.T@left.T)
    return B,dict(d=d,physical_teeth=F,edge_ps=edge_ps,rotation=rotation,total_edge_power_fraction=float(np.trace(gram)/F),
                  retained_edge_power_fraction=float(np.trace(B.T@gram@B)/d),isometry_error=float(np.linalg.norm(B.T@B-np.eye(d))))

def measure(c,o,ch,d,edge_ps,seed,calls,*,shutter=None,kind='dense',fresh=False,geometry_only=False,weight_life=96):
    # The restoring pump compensates the mean load of d independent unit inputs on each rail.
    c=replace(c,reads=1 if fresh else weight_life,fresh_matrices=False,u_ret=0. if fresh else c.u_ret)
    c,geo=legalize(c,o,ch)
    if c.model_fit!='none':raise ValueError('This subspace compiler uses a fixed direct optical program.')
    o=replace(o,fit_depletion=o.fit_depletion*d/c.teeth)
    def build(seed):
        kw=dict(opa=o);cls=ObservedSerial if ch else ObservedOPA
        if ch:kw['chain']=ch
        if shutter:
            from gated import GatedOPA,GatedSerial
            cls=GatedSerial if ch else GatedOPA;kw['shutter']=shutter
        return cls(c,seed,**kw)
    eng=[build(seed+811*j) for j in range(2)]
    B,proof=native_basis(eng[0],d,edge_ps);mat=np.kron(np.eye(c.modes),B);n=c.modes*d
    rate=eng[0].status['rate_gvec_s'];gate=gate_schedule(asdict(c))['equivalent_device_ps_linear_ramps']/50
    area=geo['combined_occupied_optical_mm2']
    if shutter and shutter.active:
        area+=.25*shutter.length_mm*c.modes
        gate+=c.modes*(eng[0].T+2*shutter.pad_ps-4*shutter.edge_ps/3)/50
    rng=np.random.default_rng(seed+9989)
    weights=np.random.default_rng(seed+21433);inputs=np.random.default_rng(seed+37117)
    calibration=np.random.default_rng(seed+26183)
    # The native physical transfer is complex anti-linear. Its restriction to
    # these real source coordinates is exactly the requested arbitrary matrix.
    W0=native_weights(np.random.default_rng(seed+7759),n,'dense');left=eng[0].logical_to_teeth@mat if eng[0].hermitian else mat
    logical=left.conj().T@(left@W0@left.T)@left.conj()
    proof['weak_all_input_basis_rms']=float(np.linalg.norm(logical-W0)/np.linalg.norm(W0))
    if geometry_only:return proof
    work=[[],[]];ret=[None,None];states=[np.zeros((1,c.modes)) for _ in eng];W=[None,None];changes=0
    for j in range(calls):
        reset=fresh or j%weight_life==0
        if reset:
            changes+=1
            for s,sim in enumerate(eng):
                W[s]=native_weights(weights,n,kind);sim.program(mat@W[s]@mat.T);ret[s]=None
                if not fresh:
                    train=sim.encode(calibration.uniform(-np.sqrt(3),np.sqrt(3),(4,n))@mat.T)
                    _,sim.pmean,_=sim.flow(train,rng,training=True)
        truth=inputs.uniform(-np.sqrt(3),np.sqrt(3),(1,n))
        field=eng[0].encode(truth@mat.T)
        for s,sim in enumerate(eng):
            reference=sim.encode(((sim.decode(field)@mat).conj()@W[s].T)@mat.T)
            truth=truth@W[s].T;target=sim.encode(truth@mat.T)
            pre,rr,st=sim.flow(field,rng,ret[s]);ret[s]=None if fresh else rr
            field,clean,states[s],exitcost,ase=sim.amplify(pre,states[s],rng)
            diff=field-target;den=np.vdot(target,target).real;inside=diff[...,sim.sl]
            gain=20*math.log10(max(1e-15,abs(np.vdot(reference,clean))/max(1e-18,np.vdot(reference,reference).real)))
            decoded=sim.decode(field)@mat
            disc=sim.decode(field)-decoded@mat.T
            work[s].append((reset,den,np.vdot(diff,diff).real,np.vdot(inside,inside).real,gain,
                         st['pump_pj'],exitcost+ase,charge(sim,j),np.linalg.norm(decoded-truth)**2,np.linalg.norm(disc)**2))
    out=[]
    for rows in work:
        reset,den,full,inside,gain,pump,ex,actual,binerr,discard=np.asarray(rows).T;cold=reset.astype(bool)
        fill=pump.mean() if fresh else (pump[cold].mean()+(weight_life-1)*pump[~cold].mean())/weight_life
        pj=fill+ex.mean()+gate
        out.append(dict(whole_record_rms=math.sqrt(full.sum()/den.sum()),native_window_rms=math.sqrt(inside.sum()/den.sum()),
                 logical_bin_rms=math.sqrt(binerr.sum()*eng[0].fs/den.sum()),off_code_basis_rms=math.sqrt(discard.sum()*eng[0].fs/den.sum()),
                 min_local_gain_db=gain.min(),p05_local_gain_db=np.quantile(gain,.05),weight_pump_pj=fill,restoration_pump_pj=ex.mean(),
                 chronological_restoration_pj=actual.mean(),gates_pj=gate,total_pj_vector=pj,with_1V_gates_fj=pj*1000/n**2,
                 all_other_power_headroom_mw=(.01*n*n-pj)*rate))
    return dict(n=n,logical_coordinates_per_mode=d,native_spatial_modes=c.modes,physical_signal_teeth_per_mode=c.teeth,
                pump_teeth=2*c.teeth-1,actual_matrices_per_layer=changes,seed=seed,calls=calls,weight_residence=1 if fresh else weight_life,
                separate_matrix_input_and_hardware_random_streams=True,
                exact_basis=proof,physical_guides=c.modes*c.parallel,restoration_guides=c.modes,rate_gvec_s=rate,
                useful_MAC_per_physical_matrix_guide_visit=n*n/(c.modes*c.parallel*eng[0].V),
                occupied_optical_mm2=area,legal_base_geometry=geo,actual_TOPS=2*n*n*rate/1000,layers=out)
