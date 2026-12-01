"""Passive natural-carrier row collection: algebra, area and finite train replay."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from output_optics import (DOT, RAILS, OutputSettings, T_PS, _fixed_transmission,
    _interleave, _shift_samples, natural_collector_geometry, output_preemphasis)
from output_trials import F, U, fresh_probes

sys.path.insert(0,str(DOT/'layout'))
from mux import geometric

HERE=Path(__file__).resolve().parent


def check_transfer(R,H,buses=None,M=256):
    """Build transfer independently from each populated input bus to R residues."""
    B=buses or F//R
    f=np.linspace(-1.5*F,1.5*F,4097)
    b=np.arange(B)
    count=[len(range(t,round(R*H),R)) for t in range(R)]
    normal=np.sqrt(R*np.dot(count,count))
    math_error=0.
    systems=[]
    for a in range(R):
        q=R*b+a
        sorter=sum(count[t]/normal*np.exp(-2j*np.pi*(f-a)*t/R)*geometric(f,count[t])
                   for t in range(R))
        spatial=geometric((f[None,:]-q[:,None])/M,M//R)
        exact=round(H*R)/normal*geometric((f[None,:]-q[:,None])/M,round(H*M))
        physical=sorter[None,:]*spatial
        math_error=max(math_error,float(np.max(abs(physical-exact))))
        systems.append(physical)
    transfer=np.asarray(systems).transpose(2,0,1)
    gram=transfer@transfer.conj().swapaxes(-2,-1)
    peak_power=float(np.max(np.linalg.eigvalsh(gram)))
    if math_error>4e-12 or peak_power>1+1e-10:
        raise ValueError((R,H,math_error,peak_power))
    geometry=natural_collector_geometry(R,B,H,M)
    return dict(fold=R,hold=H,frequency_samples=len(f),populated_buses=B,
        maximum_complex_transfer_disagreement=math_error,worst_power_singular_value_squared=peak_power,
        geometry=geometry)


def matrix_independence():
    # A real matrix W is encoded by U W U.T. Weak DFG conjugates the supplied
    # input Ux. The natural residue/slot mapping is a permutation of all rows.
    rng=np.random.default_rng(113042)
    w=rng.normal(size=(128,128))
    code=U@w@U.T
    results=[]
    for R in (2,4):
        permutation=np.array([R*b+s for s in range(R) for b in range(F//R)])
        encoded=code[permutation]
        inverse=np.argsort(permutation)
        recovered=U.conj().T@(encoded[inverse]@U.conj())
        half=U[:F//2]
        rr=np.linalg.svd(np.r_[half.real,half.imag],compute_uv=False)
        results.append(dict(fold=R,minimum_half_band_real_singular_value=float(min(rr)),
            half_band_real_rank=int(sum(rr>1.e-12)),dense_row_encoding_relative_error=float(
                np.linalg.norm(w-recovered)/np.linalg.norm(w))))
    return results


def finite_source(seed,R,H,release,fs=512,vectors=3,rotation=None,copy_products=(1.,),
                  pump_compensation=None):
    """Three independent inputs and eight independent 128-row Gaussian matrices.

    Emit all physically spurious outputs as well as the target output of each
    bus. Records extend to [-3T,4T] and include the original finite source.
    """
    t=np.arange(-3*fs,4*fs)/fs
    traces=[]
    target=[]
    inputs=np.random.default_rng(seed+18161).normal(size=(vectors,RAILS,128))
    for r in range(RAILS):
        source,ref=fresh_probes(seed+r*3001,vectors,fs,input_vectors=inputs)
        if rotation is not None:
            q=np.arange(F)
            source=source*rotation[r,q%R,q][None,:,None]
        if len(copy_products)>1:
            # Circulating pump phases compensate each sign of the passive
            # temporal replica. Include finite walkoff tails at boundaries.
            repeat=np.zeros(source.shape[:-1]+(source.shape[-1]+(len(copy_products)-1)*fs,),complex)
            for k,weight in enumerate(copy_products):
                repeat[...,k*fs:k*fs+source.shape[-1]]+=weight*source
            source=repeat
        target.append(np.fft.ifft(ref,n=fs,axis=-1)*fs)
        dt=fs//256
        taps=round(H*256)
        samples=np.arange(len(t))-3*fs+round(release*fs)
        source_t=np.arange(source.shape[-1])/fs
        byoffset=[]
        for d in range(1-R,R):
            # Demodulate at the actual receiving residue; the incoming DFG
            # envelope is referred to its true central (pumped) optical tooth.
            shifted=source*np.exp(-2j*np.pi*d*source_t)
            padded=np.pad(shifted,((0,0),(0,0),(dt,taps*dt)))
            for k in range(dt):
                padded[...,k::dt]=np.cumsum(padded[...,k::dt],axis=-1)
            end=np.clip(samples+dt,0,padded.shape[-1]-1)
            start=np.clip(samples+dt-taps*dt,0,padded.shape[-1]-1)
            # Source power includes H-times weak drive compensation, matching
            # the original whole-period row collection; global gain cancels in
            # leakage/reference ratios.
            compensation=H if pump_compensation is None else pump_compensation
            byoffset.append((padded[...,end]-padded[...,start])*(compensation/H/256))
        fields=np.empty((R,R,vectors,len(t)),complex)
        for s in range(R):
            pumped=np.arange(s,F,R)
            for a in range(R):
                carriers=np.exp(2j*np.pi*(pumped+a-s)[:,None]*t)
                fields[s,a]=np.einsum('ckt,kt->ct',byoffset[R-1+a-s][:,pumped],carriers)
        traces.append(fields)
    return np.asarray(traces),np.asarray(target),t


def full_train(records,target,s,issue_ns,fs,gate_mm=None):
    """Continuous shared bus, including all other destination/vector deposits."""
    G=s.offset_stride
    R=s.fold
    vectors=target.shape[1]
    d=np.arange(RAILS)
    base=(d//G)*G*R+d%G
    slot=s.slot_ps*fs/T_PS
    period=issue_ns*1000*fs/T_PS
    guard=6*fs
    n=int(np.ceil(period*vectors+(8*R+R*G)*slot+2*guard))
    intended=np.zeros(n,complex)
    ghost=np.zeros_like(intended)
    neighbor=np.zeros_like(intended)
    own=np.zeros((RAILS,n),complex) if gate_mm else None
    pre=output_preemphasis(s)
    def add(x,y,pos):
        k=int(np.rint(pos))
        delta=pos-k
        if abs(delta)>1e-9: y=_shift_samples(y,delta)
        x[k:k+len(y)]+=y
    center_vector=vectors//2
    for r in range(RAILS):
        for o in range(R):
            for a in range(R):
                z=records[r,o,a]*pre[o]*_fixed_transmission(a,s)
                z=_interleave(z,a,s,fs) if s.mode=='interleaver' else z/np.sqrt(R)
                end_slot=base[r]+(o+R-1-a)*G
                for v in range(vectors):
                    pos=v*period+end_slot*slot+guard-3*fs
                    add(intended if o==a else ghost,z[v],pos)
                    if v!=center_vector:
                        add(neighbor,z[v],pos)
                    elif gate_mm and o==a:
                        add(own[r],z[v],pos)

    wanted_core=[]
    ghost_core=[]
    center_target=[]
    neighbor_core=[]
    centers=center_vector*period+(base+(R-1)*G)*slot+guard
    for r,pos in enumerate(centers):
        # Register each aperture exactly to its local phase time. Deposit
        # sampled on the global clock, then translate back before comparing.
        k=int(round(pos))
        rest=k-pos
        def crop(w):
            fragment=w[k-fs:k+2*fs]
            return _shift_samples(fragment,rest)[fs:2*fs] if abs(rest)>1e-9 else fragment[fs:2*fs]
        wanted_core.append(crop(intended))
        ghost_core.append(crop(ghost))
        neighbor_core.append(crop(neighbor))
        center_target.append(target[r,center_vector])
    wanted_core=np.asarray(wanted_core)
    ghost_core=np.asarray(ghost_core)
    truth=np.asarray(center_target)
    norm=np.linalg.norm(truth)
    gain=np.vdot(truth,wanted_core)/norm**2
    power0=np.linalg.norm(wanted_core)**2
    midpoint=(centers[0]+centers[-1]+fs)/2
    left=max(0,int(midpoint-period/2))
    right=min(len(ghost),int(midpoint+period/2))
    full_ghost=np.vdot(ghost[left:right],ghost[left:right]).real/power0
    # A passive, lossless downstream demux cannot duplicate spurious energy.
    # Outside each release the worst residual gate transmission is 1e-4 in
    # power. Leave PSA gain out of this conservative equal-gain estimate.
    summary=dict(fold=R,stride=G,issue_ns=issue_ns,slot_ps=s.slot_ps,
        minimum_cross_vector_center_separation_slots=period/slot-(8*R-1),
        scalar_fit_native_gain_db=float(20*np.log10(abs(gain))),
        correct_paths_core_rms=float(np.linalg.norm(wanted_core-gain*truth)/(abs(gain)*norm)),
        all_paths_core_rms=float(np.linalg.norm(wanted_core+ghost_core-gain*truth)/(abs(gain)*norm)),
        wrong_residue_rms_in_native_apertures=float(np.linalg.norm(ghost_core)/np.sqrt(power0)),
        other_vectors_rms_in_native_apertures=float(np.linalg.norm(neighbor_core)/np.sqrt(power0)),
        before_shutter_spurious_energy_per_native_word_energy=float(full_ghost),
        outside_aperture_spurious_rms_bound_40db_gate_equal_gain=float(np.sqrt(1.e-4*full_ghost)))
    if gate_mm:
        from output_clock import periodic_network
        times,clock,rf=periodic_network(s,issue_ns*1000,gate_mm)
        all_fields=intended+ghost
        p_good=p_core=p_3=p_period=p_other=0.
        for r,c in enumerate(centers):
            # One issue-period of the fully clocked signal at output r,
            # centered on its own native word. Include former/next vector
            # arrivals and unwanted DFG residues, also when no release occurs.
            region=np.arange(int(np.ceil(c+fs/2-period/2)),int(np.ceil(c+fs/2+period/2)))
            transfer=np.interp((region-guard)*T_PS/fs,times,clock[r],period=issue_ns*1000)
            reference=own[r,region]*transfer
            unwanted=(all_fields[region]-own[r,region])*transfer
            inside=(region>=c)&(region<c+fs)
            guards=(region>=c-fs)&(region<c+2*fs)
            p_good+=np.vdot(reference[inside],reference[inside]).real
            p_core+=np.vdot(unwanted[inside],unwanted[inside]).real
            p_3+=np.vdot(unwanted[guards],unwanted[guards]).real
            p_period+=np.vdot(unwanted,unwanted).real
            p_other+=np.linalg.norm(neighbor[region][inside]*transfer[inside])**2
        summary.update(gate_mm=gate_mm,all_gate_paths_foreign_native_rms=float(np.sqrt(p_core/p_good)),
            all_gate_paths_foreign_three_word_rms=float(np.sqrt(p_3/p_good)),
            all_gate_paths_foreign_entire_period_rms=float(np.sqrt(p_period/p_good)),
            all_gate_paths_other_vectors_native_rms=float(np.sqrt(p_other/p_good)),**rf)
    return summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=HERE/'output_natural_validation.json')
    ap.add_argument('--seed',type=int,default=87431)
    a=ap.parse_args()
    output=dict(seed=a.seed,model='weak finite DFG, complete independent packets and all residues',
        independent_dense_port_checks=matrix_independence(),algebra=[],trains=[])
    for R in (2,4):
        for H in ([1.5,2.,2.5] if R==2 else [1.75,2.,2.25,2.5]):
            output['algebra'].append(check_transfer(R,H))
        fs=512
        fields,target,_=finite_source(a.seed,R,2.,1.3125 if R==2 else 1.4375,fs)
        for G in (1,2,4,8):
            for slot in (152.,180.):
                s=OutputSettings(fold=R,router='natural',offset_stride=G,slot_ps=slot)
                for issue in (6.7,slot*8*R/1000):
                    output['trains'].append(full_train(fields,target,s,issue,fs))
        print(R,output['trains'][-1],flush=True)
    a.output.write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__':
    main()
