"""Strong SFG converts one programmed data supermode to a selected idler and back.

The idler row and its shifted leakage rows are actual convolution addresses. The
data transmission of this lossless, undepleted-pump coupler is cos(pi sqrt(K* K)).
Each pass starts with vacuum on the idler band and discards residual idlers.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
sys.path.insert(0, str(ROOT / "models"))
from recirculating_circular import SLOPE_PER_PJ, PUMP_WALL_EFFICIENCY, DATA_HOP_DB

def reduce_isometry(q):
    a = q.copy()
    vecs = []
    m, n = a.shape
    for j in range(min(m-1,n)):
        v = a[j:,j].copy()
        if np.linalg.norm(v[1:]) < 1e-14:
            continue
        v[0] += np.copysign(np.linalg.norm(v),v[0])
        v /= np.linalg.norm(v)
        a[j:,:] -= 2*v[:,None] * (v @ a[j:,:])
        padded = np.zeros(m); padded[j:] = v
        vecs.append(padded)
    return vecs,np.sign(np.diag(a[:n,:]))

def program(w, mode):
    n = len(w)
    u,s,vt = np.linalg.svd(w)
    scale=max(1.,float(s[0]))
    if mode=="svd":
        left,ls=reduce_isometry(u); right,rs=reduce_isometry(vt.T)
        return (right,ls*rs*s/scale,left[::-1],scale,n)
    if mode=="dilation":
        a=np.vstack((w/scale,(vt.T*np.sqrt(np.maximum(1-(s/scale)**2,0)))@vt))
        vecs,sign=reduce_isometry(a)
        return ([],np.r_[sign,np.ones(n)],vecs[::-1],scale,2*n)
    raise ValueError(mode)

def transfer(w,mode,leak=0.,pulse_error=0.):
    n=len(w); pre,diagonal,post,scale,m=program(w, mode)
    x=np.eye(m,n)
    def apply(v,x):
        if not leak:
            return x+(np.cos(np.pi*(1+pulse_error))-1)*v[:,None]*(v@x)
        k=np.zeros((5,m))
        k[0]=v
        for i,r in enumerate((-2,-1,1,2),1):
            if r>0: k[i,r:]=leak*v[:-r]/abs(r)
            else: k[i,:r]=leak*v[-r:]/abs(r)
        _,s,vt=np.linalg.svd(k,full_matrices=False)
        return x+vt.T@((np.cos(np.pi*(1+pulse_error)*s)-1)[:,None]*(vt@x))
    for v in pre: x=apply(v,x)
    x=diagonal[:,None]*x
    for v in post: x=apply(v,x)
    return x[:n]*scale

def dense(n,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    w=rng.normal(size=(2,n,n))
    return w/np.linalg.norm(w,axis=2,keepdims=True)
def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def run(mode,number,parent,seed=261126):
    rows=[]
    for n in (8,16,24,32,48,64,96,128):
        a,b=dense(n,seed)
        pre,d,post,scale,m=program(a,mode)
        visits=len(pre)+len(post)
        p=visits*np.pi**2/(4*SLOPE_PER_PJ*PUMP_WALL_EFFICIENCY)
        eg=1000*p/(n*n)
        exact=transfer(a,mode); next_stage=transfer(b,mode)
        stress={}
        for leak,err in ((.01,0),(.03,0),(.1,0),(0,.01),(0,.05),(.03,.02)):
            x=transfer(a,mode,leak,err); y=transfer(b,mode,leak,err)@x
            stress[f"leak_{leak}_rotation_{err}"]=dict(single=relative(x,a),two_stage=relative(y,b@a))
        rows.append(dict(width=n,programmed_pump_teeth=m,generated_idler_teeth=2*m-1,guide_visits=visits,
                         useful_macs_per_guide_visit=n*n/max(1,visits),one_core_guides=1,
                         installed_at_1gvec_s_single_packet=int(np.ceil(visits*.32)),
                         pump_span_thz=(m-1)*.025,required_end_gain_db=20*np.log10(scale)+visits*DATA_HOP_DB,
                         pump_wall_pj_vector=p,fresh_pump_only_fj_mac=eg,
                         shared_matrix_17_columns_pump_only_fj_mac=eg*(1+16*(1-.99*10**(-.8/10)))/17,
                         ideal_single=relative(exact,a),ideal_two_stage=relative(next_stage@exact,b@a),stress=stress))
    if mode=="svd":
        name="Native-band supermode reflections with a singular-value attenuator"
        construction="An N-tooth complex pump addresses the central convolution row of a mode-selective SFG guide. At pi rotation the coherent upconversion and return implement I-2vv*. QR Householder factors implement both singular-vector banks; one programmable attenuator per tooth supplies sigma/sigma_max and signs. Signal returns on its native data teeth after every pass."
    else:
        name="Ancillary vacuum teeth replace one serial singular-vector bank"
        construction="Lift W/s to the isometry [W/s;sqrt(I-W*W/s^2)] on 2N data teeth. A thin Householder QR uses N programmable pi SFG rotations and sign ramps. Launch the additional N modes in vacuum, keep and restore the first N outputs; external ports retain N modes."
    result=dict(sequence=number,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent=parent,name=name,construction=construction,
                hypothesis="Strong conversion and backconversion about a single selected Hankel row give a lossless native-band reflection.",
                falsifier="Suppression of other shifted pump rows inside the guide and pi pulse areas must hold over the full comb. Simulate the exact small-rank cos(pi sqrt(K*K)) for four undesired idler rows and area error; post-mixer filtering does not implement this rejection.",
                physical_scope="Pump-only projection using 4x archive .008/pJ matched-mode slope, 25% wall delivery, extrapolated to pi strong conversion and joint loaded spectra. Two orthogonal output banks, singular-value shaper/dump, band-limiting hardware, global brightness, optical noise, saturation, finite guard, read/write and phase locking remain unqualified. Required terminal gain includes 0.4 dB/visit and sigma_max^2. 17-column case assumes same matrix and each physical pump slot has a 99% usable return before 0.8 dB transit; no guide backconversion or pump reservoirs physically verified. Fresh unrelated matrices earn no reuse credit.",
                rows=rows)
    (OUT/f"proposal-{number:03}.json").write_text(json.dumps(result,indent=2)+"\n")
    for r in (rows[0],rows[4],rows[-1]):
        print(n if False else r['width'],r['guide_visits'],r['fresh_pump_only_fj_mac'],r['ideal_two_stage'],r['stress']['leak_0.03_rotation_0']['two_stage'])
if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
