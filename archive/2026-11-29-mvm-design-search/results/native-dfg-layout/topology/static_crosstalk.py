"""Same-frame and adjoining-frame bus leakage into circulating scalar rings."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from static_input import StaticInput, duplicated_crop
from residual import cross
from study import timed, N


def run(seed,er):
    rg=np.random.default_rng(np.random.SeedSequence([seed,N]))
    w=rg.normal(size=(N,N));w/=np.linalg.norm(w,axis=1,keepdims=True)
    x=rg.normal(size=(64,N))
    db=.2-(.03-10*math.log10(1-1e-4)-.012)
    st=StaticInput(w,4,29.,180000,.032,1200.,6,1.08,.8,8,4,
        output_db=1.,isolation_db=40.,lap_extra_db=db,
        facet_isolation_db=40.,facet_offset=.7)
    # Time in integer samples. At six samples per 0.625 ps slip, each grid phase
    # is exactly 640 samples. Vectors 5–55 have all previous/future x available.
    active=np.arange(5,56)
    ns=st.ns; n=ns+st.ext; grid=640; period=18*grid; lap=5*grid
    r=np.zeros((2,len(active),ns),complex)
    field=timed(x,ns)*st.norm/math.sqrt(st.B)
    lo=math.atan(.01)
    t=(np.arange(2*ns)+.5)*40/ns
    splice=lo+(math.pi/2-2*lo)*ndtr((t-40)*2.563103/1.5)
    ext=np.concatenate((field*np.cos(splice[:ns]),field*np.sin(splice[ns:])),axis=1)/np.sqrt(2)
    dmm=40*.299792458/2.2
    ext[:,ns:]*=10**(-.03*dmm/10/20)
    overlaps=[]
    for b in range(4):
        off=b*ns//4
        s=np.broadcast_to(st.amp*duplicated_crop(field[active],15,st.up,b),(2,len(active),n)).copy()
        i=np.zeros_like(s)
        trunk=(30-b*10)*.299792458/2.2
        old=st.facet*np.exp(1j*.53*b)
        new=st.facet*np.exp(1j*(np.pi+.53*b+st.facet_offset+.03))
        for j in range(16):
            if j:
                positions=j*lap+np.arange(n)+off
                source_delta=positions//period
                src=positions%period
                ok=src<ns*2
                if ok.any():
                    where=np.flatnonzero(ok)
                    leak=ext[active[:,None]+source_delta[ok][None,:],src[ok][None,:]]
                    s[1][:,where]+=st.amp*10**(-er/20)*10**(-(.3+.03*trunk/10)/20)*leak
                    overlaps.append(dict(branch=b,visit=j,overlap_ps=ok.sum()*40/ns))
            s,i=cross(s,i,old)
            p=st.fields[b,j]
            z=np.zeros_like(p)
            np.divide(np.sinh(abs(p))*p,abs(p),out=z,where=abs(p)>0)
            c=np.cosh(abs(p))
            s,i=c*s+z*i.conj(),c*i+z*s.conj()
            s,i=cross(s,i,new)
            if j!=15:
                s*=st.ds
                i[:,:,:-st.up]=st.di*i[:,:,st.up:]
                i[:,:,-st.up:]=0
        r+=(i[:,:,:ns]+st.bleed*s[:,:,:ns])*st.amp*st.output_trans/(2*st.norm)
    err=r[1]-r[0]
    return dict(seed=seed,er_db=er,measured_vectors=len(active),overlaps=overlaps,
        single_stage_full_window_rms=float(np.linalg.norm(err)/np.linalg.norm(r[0])),
        worst_vector=float(np.max(np.linalg.norm(err,axis=1)/np.linalg.norm(r[0],axis=1))))


if __name__=='__main__':
    rows=[run(seed,er) for seed in (101,36117) for er in (30,40)]
    Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2)+'\n')
