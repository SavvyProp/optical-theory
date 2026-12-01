"""Propagate earlier-vector residue in the single-switch layout.

Forty independent signed vectors at 1.2 ns. Fixed compiled, finite-packet type-II
pump fields, 16 pumped traversals, 2 dark clears. Ideal clocked switching in
the correct slot with finite closed-port extinction. The active three-wave map
includes stimulated amplification in both directions under undepleted pumps.
Reports contamination of the actually released slot relative to a run relaxing
only the through-leakage of cross-state gates. Does not model wrong-arm transfer
through finite register windows outside the release slot or source noise.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'results/native-dfg-15min/compiler'))
from handoff import OpticalStage, window
from study import N, tap_guard, timed


def cross(s,i,f):
    t=math.sqrt(1-abs(f)**2)
    return t*s-f.conjugate()*i, f*s+t*i


def compare(seed, er, capture=None):
    rng=np.random.default_rng(np.random.SeedSequence([seed,N]))
    w=rng.normal(size=(N,N))
    w/=np.linalg.norm(w,axis=1,keepdims=True)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(40,N))
    reduction=.03-10*np.log10(1-1.e-4)-.012
    st=OpticalStage(w,4,29.,180000,.032,1200.,8 if capture is None else 6,1.08,.8,8,4,
        output_db=1.,isolation_db=40.,lap_extra_db=.2-reduction,
        facet_isolation_db=40.,facet_offset=.7)
    base=tap_guard(timed(x,st.ns)*st.norm/2,15,st.up,1.5,0,.3)
    through=10**(-.03/20)/np.sqrt(1+10**(-er/10))
    ell=through*10**(-er/20)
    traces=np.zeros((2,len(x),N),complex)
    initial_size=[]
    for b in range(4):
        ph=st.facet*np.exp(1j*.53*b)
        po=st.facet*np.exp(1j*(np.pi+.53*b+st.facet_offset))
        for vec in range(len(x)):
            lane=vec%5
            if vec<5:
                if vec==0:
                    chain=np.zeros((5,2,2,base.shape[1]),complex)
            s,i=chain[lane,0],chain[lane,1]
            s=s.copy();i=i.copy()
            initial_size.append(np.linalg.norm(s[1])*ell+np.linalg.norm(i[1]))
            for visit in range(18):
                if visit==0:
                    s[0]=through*base[vec]
                    s[1]=through*base[vec]+ell*s[1]
                elif visit<16:
                    s*=through
                else:
                    s[0]=0
                    s[1]*=ell
                # In the two clearing slots pump is off. Facet mixing remains
                # physical, so residual data may reach the idler before the dump.
                s,i=cross(s,i,ph)
                if visit<16:
                    pump=st.fields[b,visit]
                    v=np.zeros_like(pump)
                    np.divide(np.sinh(abs(pump))*pump,abs(pump),out=v,where=abs(pump)>0)
                    c=np.cosh(abs(pump))
                    s,i=s*c+v*i.conj(),i*c+v*s.conj()
                s,i=cross(s,i,po)
                if capture is not None:
                    outgoing=(through if visit>=15 else ell)*(i[1]+st.bleed*s[1])
                    capture(b,vec,visit,outgoing)
                if visit==15:
                    y=through*(i[:,:st.ns]+st.bleed*s[:,:st.ns])
                    registered=window(st,b,y,None)
                    phase=st.reg[b]
                    traces[:,vec]+=np.fft.fft(registered,axis=1)[:,:N]/st.ns*phase*st.output_trans/(2*st.norm)
                if visit<15:
                    i*=through
                else:
                    i[0]=0
                    i[1]*=ell
                s*=st.ds/st.amp
                i[:,:-st.up]=i[:,st.up:]*st.di/st.amp
                i[:,-st.up:]=0
            chain[lane,0]=s
            chain[lane,1]=i
    reference,finite=traces
    delta=finite-reference
    return dict(seed=seed,er_db=er, independent_inputs=len(x),
        rms_release_slot_field_contamination=float(np.linalg.norm(delta)/np.linalg.norm(reference)),
        maximum_per_vector=float(np.max(np.linalg.norm(delta,axis=1)/np.linalg.norm(reference,axis=1))),
        max_previsit_contamination_norm_before_split_normalization=float(max(initial_size)))


if __name__=='__main__':
    rows=[compare(seed,er) for seed in (101,36117) for er in (20,30,40)]
    (HERE/'residual.json').write_text(json.dumps(rows,indent=2)+'\n')
