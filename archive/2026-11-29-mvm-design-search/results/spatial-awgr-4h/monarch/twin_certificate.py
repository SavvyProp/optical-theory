"""All complex field paths from 128 real basis columns, using the two physical pump bands."""
import json
import numpy as np
from tile_packet import HERE,make_w
from twin_study import configs
from iq_pair import iq
from twin_band import TwinBand


def one(c,kind):
    n=c['m']*c['k'];W=make_w(np.random.default_rng(541032),2*n,kind);o=TwinBand({**c,'cg_steps':0,'joint_epochs':0,'image_cells':1,'image_pump_walk_ps':0.,'image_idler_walk_ps':0.,'image_gdd_fs2':0.,'image_guide_db':0.,'image_pump_guide_db':0.},W,701)
    m,k,F=o.m,o.k,o.fs;fr=o.freqs.ravel();fi=-o.gap-fr;axis=np.rint(o.axis).astype(int);p=np.fft.fft(np.asarray(o.pumps),axis=-1)/F
    lo=min(o.bins);hi=max(o.bins);r=np.arange(lo-fr.max(),hi-fi.min()+1);H=o.awgr.transfer(fr)[:,o.wire[np.arange(n)//k],np.arange(n)]
    h0=o.txlevel*o.port**2*o.guidepass**(m-1)*np.sqrt(o.gain);code=iq(np.eye(2*n));physical_data=(code*o.native_phase.ravel())
    y=np.zeros((2*n,m,len(r)),complex);sets=set()
    for q in range(m):
        for t in range(m):
            g=(q-t)%m;v=physical_data*H[g];sig=np.cosh(o.mono)*v;img=o.bridge*o.kappa*v.conj()
            for f,fields in [(fr,sig),(fi,img)]:
                u=f[:,None]+r[None,:];sl=(u>=lo)&(u<=hi);y[:,q]+=h0*fields.conj()@(p[t,q,u%F]*sl)
            sets.update((o.offsets[q]+axis[abs(p[t,q])>1e-10]).tolist())
    take=(r>=0)&(r<k);native=y[:,:,take]*o.fband[:k]*o.post[:k];goal=iq(W.T).reshape(2*n,m,k)*o.native_phase
    return dict(matrix=kind,N_real=2*n,complex_teeth=n,max_abs=float(np.max(abs(native-goal))),basis_relative=float(np.linalg.norm(native-goal)/np.linalg.norm(goal)),
       exterior_relative_norm=float(np.linalg.norm(y[:,:,~take])/np.linalg.norm(y[:,:,take])),reachable_raw_idler_bins=[int(r.min()),int(r.max())],actual_global_addresses=len(sets),
       physical_source_span_bins=max(sets)-min(sets),source_Delta_GHz=c['pitch'],matrix_controls_per_physical_guide_visit=(2*n)**2/m**2)

if __name__=='__main__':
    c=next(configs())[1];a=[one(c,k) for k in ['dense','rank-half','permutation','householder']];assert max(v['basis_relative'] for v in a)<1e-10
    (HERE/'twin-band-basis.json').write_text(json.dumps(a,indent=1))
