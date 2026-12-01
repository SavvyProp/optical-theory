"""Loss-accounted temporal butterfly coding of independent W·X columns before
a native flat-guide MVM, decoding each public layer before the next consumes it.
"""
from math import log2
import numpy as np
from scipy.linalg import hadamard
from bs_modes import BRIGHTNESS,record,relative
from bounded_stress import make
from temporal_depletion import prep
from resident_loop import one_stage
from distribute import EU


def transforms(T,x,method):
    if method=='identity':return np.eye(T,dtype=complex)
    F=hadamard(T)/np.sqrt(T);rg=np.random.default_rng(864)
    if method=='walsh':return F
    if method=='fixed_phase':return F*np.exp(1j*rg.uniform(0,2*np.pi,T))
    # This run is an upper sensitivity for an adaptive front-end. Comparing
    # candidates needs advance knowledge of all held optical input columns.
    library=[np.eye(T),F];library.extend(F*np.exp(1j*rg.uniform(0,2*np.pi,T)) for _ in range(16))
    def worst(u):
        z=u@x
        return np.max(abs(np.fft.ifft(z,n=8*x.shape[1],axis=1))*8*x.shape[1])
    return min(library,key=worst)


def batch(n,T,kind):
    rg=np.random.default_rng(880+n)
    w,v,*_=make(n,'constant','none')
    x=rg.uniform(-1,1,(T,n))+1j*rg.uniform(-1,1,(T,n))
    if kind=='single_peak':
        x[4]=1.
    if kind=='many_related':
        x=(np.ones((T,n))+.035*x)*np.exp(1j*np.where(np.arange(T)%2,0,np.pi))[:,None]
    if kind=='orthogonal_freq':
        x=np.exp(2j*np.pi*np.arange(T)[:,None]*np.arange(n)[None,:]/T)
    y=x@w.T;z=y@v.T
    scale=np.maximum.reduce([np.max(abs(xx),axis=1) for xx in (x,y,z)]+[np.ones(T)])
    return w,v,x/scale[:,None]


def crest(x):
    return float(np.max(abs(np.fft.ifft(x,n=x.shape[1]*8,axis=1)*x.shape[1]*8)**2))


def optical_stage(prog,x,method,epi,bound,depthloss):
    T,n=x.shape;F=transforms(T,x,method);encoded=F@x
    yy,bank=one_stage([prog]*T,encoded,epi,T,'weight','fixed','aperture',.8,bound)
    decoded=F.conj().T@yy
    network_active=np.linalg.norm(F-np.eye(T))>1.e-10
    depths=int(log2(T)) if network_active else 0;eta=10**(-depths*depthloss/10)
    mac=T*n*len(prog['H'])
    extra=(1-eta)*1000*EU*(np.linalg.norm(x)**2+np.linalg.norm(decoded)**2)/(.121*mac)
    # Both input and output temporal networks are individually restored as
    # native components (small amps can be combined with engine amps subject
    # to the per-device 20dB ceiling).
    noise_per_network=1.58*(1/eta-1)
    ub=np.fft.ifft(x,n=8*n,axis=1)*8*n
    invariant_floor=float(np.max(np.mean(abs(ub)**2,axis=0)))
    return decoded,dict(engine=bank,coding=method,active=bool(network_active),passive_2x2_couplers_per_module=T*depths,
        temporal_depth_per_front_or_back=depths,selected_network_loss_db=depths*depthloss,
        native_extra_gain_noise_photons_per_mode_per_bank=float(noise_per_network),extra_amp_fj_mac=extra,
        total_partial_fj_mac=bank['partial_freshstart_fj_mac']+extra,before_time_peak=crest(x),after_time_peak=crest(encoded),
        minimum_possible_largest_time_power_for_any_unitary_batch_transform=invariant_floor,
        public_peak_native=float(np.max(abs(x))),max_internal_coordinate=float(np.max(abs(encoded))),
        latency_at_least_input_packets=T,max_encoded_sample_time_ps=(T-1)*40,
        temporal_buffer_paths_for_spatial_unroll=T,advance_input_knowledge_required=method=='adaptive_library')


def run(n,b,cap,k,T,kind,method,epi=1.,depthloss=.1):
    w,v,x=batch(n,T,kind);a=prep(w,b,cap,k,'none',25);d=prep(v,b,cap,k,'none',25)
    pre=max(1.,a['greq']/100,d['greq']/100)
    mid,r=optical_stage(a,x,method,epi,pre,depthloss)
    out,q=optical_stage(d,mid,method,epi,pre,depthloss)
    y=x@w.T;truth=y@v.T
    rel=relative(out,truth)
    pers=np.linalg.norm(out-truth,axis=1)/np.maximum(np.linalg.norm(truth,axis=1),1.e-14)
    return dict(n=n,b=b,cap=cap,kappa=k,T=T,kind=kind,method=method,epi=epi,first=r,second=q,
        deterministic_independent_columns_error=rel,worst_column_error=float(np.max(pers)),native_hidden_error=relative(mid,y),
        all_truth_amplitudes_bounded=float(max(np.max(abs(z)) for z in (x,y,truth))),partial_total_fj_mac=.5*(r['total_partial_fj_mac']+q['total_partial_fj_mac']),
        useful_native_macs_per_module=T*n*n)


def r21():
    data=[run(n,b,cap,k,T,kind,method) for n,b,cap,k in ((16,2,40,1.7),(32,3,128,1.7))
          for T in (8,16) for kind in ('ordinary','single_peak','many_related','orthogonal_freq')
          for method in ('identity','walsh','fixed_phase','adaptive_library')]
    record(21,parent=19,name='Column-mixed batch GEMM with two loss-accounted temporal butterflies around a resident nonlinear optical matrix',
       hypothesis='When independent X columns share W, a carefully chosen unitary mix before the nonlinear core can spread temporal peak stress over many different packets. Decode separately at each native module boundary. Only X matrix columns are mixed; every useful MAC is still from the original independent batch.',
       construction='A T×T fixed normalized Walsh butterfly, optional fixed column phases, or a candidate library transforms the full input packets. Compute W on the encoded packets with one resident shape per row group and 8 stationary reference heads in a real loaded pump loop. An inverse fixed passive network reconstructs the original T outputs before the public next module. T=8,16, all desired coordinates of input, hidden and output ≤1. Include ordinary, isolated crest, near-collinear independent and orthogonal-column inputs. A nominal T=16 uses 32 fixed 2×2 couplers per transform, 64 per optical MVM module, with temporal demux/delays beyond them.',
       falsifier='For any unitary column transform at any retarded time, total intensity across the T columns is exactly invariant, so its averaged intensity lower-bounds the best possible group peak. Measure encoded temporal and native peaks, four-field conversion, recirculated mode fields, per-column errors after decoding and additional coherent restoration energy. A mixed uniform group can concentrate into one pulse as easily as dilute an isolated pulse. An adaptive library can observe the full batch only with extra latency and monitor/control cost.',
       constraints='Same native reference/gain as 017–019, assumed 0.1 dB per butterfly depth; coherent input/output compensation charged separately, quantum noise per module declared but excluded from deterministic errors. One fixed matrix handles arbitrary complex independent X under every transform. Batch latency and optical storage (T−1)·40 ps minimum are explicit. Fresh single-vector matrices cannot benefit from this coded-batch scheduling and remain in prior matched controls.',tested=data)
if __name__=='__main__':r21()
