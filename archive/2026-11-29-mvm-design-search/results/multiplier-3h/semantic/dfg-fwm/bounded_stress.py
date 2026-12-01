"""Independent dense orthogonal/unitary targets with required coordinates
inside full scale at all three native ports, including localized time fields.
"""
from math import pi
import numpy as np
from scipy.linalg import null_space
from temporal_depletion import prep,one_layer
from bs_modes import relative,record


def map_vectors(x,y,rng,complex_w):
    x=x/np.linalg.norm(x);y=y/np.linalg.norm(y)
    xp=null_space(x.conj()[None,:]);yp=null_space(y.conj()[None,:])
    a=rng.normal(size=(len(x)-1,len(x)-1))
    if complex_w:a=a+1j*rng.normal(size=a.shape)
    u,r=np.linalg.qr(a);u=u*(np.conj(np.diag(r))/abs(np.diag(r)))
    w=y[:,None]*x.conj()[None,:]+yp@u@xp.conj().T
    assert np.linalg.norm(w@w.conj().T-np.eye(len(x)))<1.e-10
    return w


def make(n,case,code):
    rg=np.random.default_rng(831+n)
    chirp=(pi*np.arange(n)**2/n) if code=='formal' else np.zeros(n)
    if case=='constant':
        x=np.ones(n);y=np.ones(n);z=np.ones(n)
    elif case=='sign':
        x=np.sign(np.cos(chirp+.1));y=x.copy();z=-x
    elif case=='complex':
        x=np.exp(1j*chirp);y=x.copy();z=np.exp(.6j)*x
    elif case=='dark':
        x=np.ones(n)/np.sqrt(2);y=np.arange(n)%2.;z=np.flip(y).copy()
    else:raise ValueError(case)
    w=map_vectors(x,y,rg,case=='complex');v=map_vectors(y,z,rg,case=='complex')
    assert np.max(abs(w@x-y))<1.e-10 and np.max(abs(v@y-z))<1.e-10
    return w,v,x,y,z


def run(n,b,cap,k,case,code):
    w,v,x,ideal_y,ideal_z=make(n,case,code)
    a=prep(w,b,cap,k,code,35);d=prep(v,b,cap,k,code,35)
    pre=max(1,a['greq']/100,d['greq']/100);rg=np.random.default_rng(820)
    # Body of held-out random columns is scaled once at its input such that
    # all three ideal native fields are within full scale coordinate-wise.
    reg=rg.uniform(-1,1,(6,n))+1j*rg.uniform(-1,1,(6,n))
    y0=reg@w.T;z0=y0@v.T
    scale=np.maximum.reduce([np.ones(len(reg)),np.max(abs(reg),axis=1),np.max(abs(y0),axis=1),np.max(abs(z0),axis=1)])
    xx=np.vstack([reg/scale[:,None],x])
    truth=xx@w.T@v.T
    assert np.max(abs(truth))<=1+1e-10 and np.max(abs(xx@w.T))<=1+1e-10
    rows=[]
    for epi,life,spent in ((.3,1,'weight'),(1.,1,'weight'),(1.,17,'weight'),(1.,1,'reference'),(3.,1,'weight'),(8.1923,1,'weight')):
        y,_,R=one_layer(a,xx,pre,epi,life,spent)
        z,_,T=one_layer(d,y,pre,epi,life,spent)
        ideal=xx@a['H'].T@d['H'].T
        rows.append(dict(epi2_pj=epi,life=life,spent=spent,ordinary_heldout_rms=relative(z[:-1],truth[:-1]),
            targeted_heldout_error=relative(z[-1],ideal_z),targeted_undepleted_error=relative(ideal[-1],ideal_z),
            targeted_first_error=relative(y[-1],ideal_y),
            max_amplitude_in_ideal_ports=float(max(np.max(abs(xx)),np.max(abs(xx@w.T)),np.max(abs(truth)))),
            max_per_coordinate_dark_leak=float(np.max(abs(z[-1][abs(ideal_z)<1.e-12]))) if np.any(abs(ideal_z)<1.e-12) else None,
            max_integrator_invariant=max(R['max_integrator_invariant'],T['max_integrator_invariant']),
            min_reference_modal_survival=min(R['worst_mode_matched_reference_energy_ratio'],T['worst_mode_matched_reference_energy_ratio']),
            min_weight_modal_survival=min(R['worst_mode_matched_weight_energy_ratio'],T['worst_mode_matched_weight_energy_ratio'])))
    return dict(n=n,b=b,cap=cap,kappa=k,case=case,code=code,pre_gain=pre,other_dense_degrees_of_freedom=(n-1)*(n-2)//2,
        ideal_native_input_max=float(max(abs(x))),ideal_hidden_max=float(max(abs(ideal_y))),ideal_native_output_max=float(max(abs(ideal_z))),
        true_row_norm_range=[float(min(np.linalg.norm(w,axis=1))),float(max(np.linalg.norm(w,axis=1)))],trials=rows)


def r18():
    data=[run(n,b,cap,k,case,code) for n,b,cap,k in ((16,2,40,1.7),(32,3,128,1.7),(64,3,256,1.65))
          for case,code in (('constant','none'),('dark','none'),('sign','formal'),('complex','formal'))]
    record(18,parent=17,name='Four-field bounded-input/hidden/output stress on arbitrary dense orthogonal and unitary matrices',
        hypothesis='Severe strong-conversion failures might arise from only out-of-range desired answers. Select exact dense orthogonal/unitary matrices whose prescribed three public native fields all have coordinate magnitudes ≤1, yet one legal input remains spectrally crest-aligned after a static gauge.',
        construction='For unit norm x,y pick arbitrary independent Haar U on the (N−1)-dimensional complements and build W=yx†+Y⊥UX⊥†. Set W2 independently to map y to prescribed z. All manufactured matrices are full rank, row norms one and condition one. The family retains (N−1)(N−2)/2 adjustable real dimensions after locking one input-output pair. Signed constant, sign-aligned, flat complex chirps and exact zero alternating outputs are included. Six further independent columns are input scaled once so all their ideal native fields stay within range. Both matrices are physically recompiled without reference to held-out X.',
        falsifier='Use complete depleted four-field solution to compare ordinary and prescribed legal columns, absolute output leakage on exact zeros and in-mode surviving control light. Raw ideal field, hidden field and final desired coordinates must all be within one; a counterexample on this subset challenges a claimed arbitrary full-matrix tolerable-error operating point even if a wider optical dynamic range is available. Small tested error remains a simulation.',
        constraints='All source assumptions of 016–017 are retained. +20 dB max on each of the two boosts, broad flat matched guide, finite 25 GHz-pitch masks, 0.3 dB guide and 1 dB external base loss, optional compensated native chirp filter. The exact stress comprises just one specified legal input per independent W pair, separate from six ordinary legal columns. Quantum noise excluded from deterministic error and cannot improve this error systematically.',tested=data)
if __name__=='__main__':r18()
