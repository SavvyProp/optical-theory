"""Rectangular-depth two-sided elimination in the parity-interleaved nonlinear mesh."""
import json
from datetime import datetime,timezone
import numpy as np
from neighbor_cell import native,compile as triangular
from coherent_bands import OUT,dense,relative
from subvisits import HNU_DATA

def rotation(th):
    c,s=np.cos(th),np.sin(th)
    return np.array([[c,-s],[s,c]])

def compile_o(a):
    # a = D times chronological layer word. Positive row convention R=[c,-s;s,c].
    A=a.copy();n=len(A);L=[];R=[]
    for d in range(n-1):
        if d%2==0:
            for j in range(d+1):
                r=n-j-1;i=d-j
                p,q=A[r,i:i+2]
                th=np.arctan2(-p*(1 if q>=0 else -1),abs(q))
                A[:,i:i+2]=A[:,i:i+2]@rotation(th);R.append((i,th))
        else:
            for j in range(d+1):
                i=n+j-d-2;p,q=A[i:i+2,j]
                th=np.arctan2(-q*(1 if p>=0 else -1),abs(p))
                A[i:i+2]=rotation(th)@A[i:i+2];L.append((i,th))
    ds=np.sign(np.diag(A))
    np.testing.assert_allclose(A,np.diag(ds),atol=1e-10)
    gates=[(i,-t) for i,t in R]+[(i,-t*ds[i]*ds[i+1]) for i,t in reversed(L)]
    last=np.full(n,-1,int);layers=[]
    for i,th in gates:
        level=1+max(last[i:i+2]);last[i:i+2]=level
        if level==len(layers):layers.append([])
        layers[level].append((i,th))
    O=np.eye(n)
    for layer in layers:
        for i,th in layer:O[i:i+2]=rotation(th)@O[i:i+2]
    np.testing.assert_allclose(ds[:,None]*O,a,atol=1e-10)
    return layers,ds

def program(w):
    n=len(w);u,d,vt=np.linalg.svd(w);sc=max(1.,1.02*d.max())
    U,su=compile_o(u.T);V,sv=compile_o(vt)
    def taps(layer,sgn):
        h=np.zeros(2*n-1)
        for i,th in layer:h[2*i+1]=sgn*(-1)**i*th
        return 'odd',h
    diag=np.zeros(2*n-1);diag[::2]=np.arccos(np.clip(su*sv*d/sc,-1,1))
    return [taps(l,1) for l in V]+[('even',diag)]+[taps(l,-1) for l in reversed(U)],sc

def main():
    rows=[]
    for n in (4,7,8,15,16,24,32,48,64,96,128,192,256):
        ws=dense(n,261126);rp=[program(w) for w in ws];tp=[triangular(w) for w in ws];res=[]
        for title,c in [('rectangular',rp),('triangular',tp)]:
            p,s=c[0];a,l=native(p,s);b,_=native(*c[1]);np.testing.assert_allclose(a,ws[0],atol=1e-10)
            pump=1000*sum(np.vdot(h,h).real for _,h in p)/(.032*.25*n*n)
            fixed=2e3*(np.pi/2)**2/(.032*.25*n*n);end=60000*HNU_DATA*(1-s**-2)/(.121*n)
            stress=dict(exact=relative(b@a,ws[1]@ws[0]))
            for label,bits,leak,bias in [('9bit',9,0.,0.),('9bit_common_1pct',9,0.,.01)]+([('9bit_3pct_sidelobe',9,.03,0.)] if n<=48 else []):
                a1,_=native(*c[0],bits,leak,bias);b1,_=native(*c[1],bits,leak,bias)
                stress[label]=relative(b1@a1,ws[1]@ws[0])
            res.append(dict(layout=title,main_visits=len(p),largest_teeth_loaded_in_one_step=int(max(np.count_nonzero(h) for _,h in p)),
                active_rotation_weights=sum(np.count_nonzero(h) for _,h in p).item() if isinstance(sum(np.count_nonzero(h) for _,h in p),np.generic) else sum(np.count_nonzero(h) for _,h in p),
                fresh_main_pump_fj_mac=pump,inline=l,terminal=end,cold_boundaries=fixed,scope_total_fj_mac=pump+l+end+fixed,
                raw_frequency_slots=2*n-1,loaded_area_squared_per_dense_mac=float(sum(np.vdot(h,h).real for _,h in p)/n**2),stress=stress))
        rows.append(dict(width=n,entries=res));print(n,flush=True)
    doc=dict(sequence=48,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='030/031/regroup after 046',
       name='Parallel Clements-depth rotating Hankel rows with one independently pumped difference-selected SFG guide',
       construction='Apply alternating right and left adjacent eliminations to W’s independent left and right singular bases. Commute the terminal signs into their signed central singular attenuator. Greedily schedule disjoint adjacent rotations into layers, encode all active rotation angles as odd anti-diagonal taps and execute the full layer in one traversal of the existing parity interleaved nonlinear cell. Only even taps run in the single central singular layer. Decode the external native data band by the same fixed parity boundary. Each complex native x is supported for a signed real W.',
       hypothesis='A two-sided rectangular factorization can nearly halve cold guide depth and accumulated inter-pass amplification and noise while preserving one guide and its 2N−1 addressed pump frequencies. It may also reduce total useful angle-squared pump work.',
       falsifier='All-basis test 13 non-fixed matrix widths through 256 (including odd widths), verify both arbitrary matrices at nominal and chained stress after control quantization, area offset and finite phase-matching sidelobes. Compare directly with previous triangular wavefront on identical W, tooth allocation and gain assumptions.',
       assumptions='The rectangular optical factorization is established; novelty tested here is scheduling its simultaneous rotations in an anti-diagonally pumped frequency converter. No free cold mask reuse. Independent programmed pump teeth .032/pJ,25% wall; same 0.5dB inline per visit and conditional 12.1% gain, two cold parity port translators. Exact physical phase-matching requires the longitudinal dispersion/delay check of 031. Loaded signal-pump dynamics and accumulated stochastic noise are unmodeled. Matrix amplitude conditioning is the actual supplied dense test pair.',
       sources=['https://doi.org/10.1364/OPTICA.3.001460'],rows=rows)
    (OUT/'proposal-048.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':main()
