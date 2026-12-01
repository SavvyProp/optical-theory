"""Verify absolute ideal branch sums on all basis columns and on a two-matrix native cascade."""
import json
import math
from types import SimpleNamespace

from sweep import HERE, FROZEN
from stationary_edge import native_basis, pair_code
import numpy as np


def test(r, seed=220028):
    n, h, F, lanes = (r[k] for k in ('n','rails','teeth','lanes'))
    low, rem=divmod(n//2,h)
    widths=[2*(low+int(j<rem)) for j in range(h)]
    offsets=np.cumsum([0]+widths)
    C=pair_code(F,'flat')
    helper=SimpleNamespace(k=F,hermitian=True,T=1000/r['pitch'],logical_to_teeth=C)
    if r['reserved_slots']:
        B,proof=native_basis(helper,max(widths),FROZEN['edge'],'raised-cosine-4')
    else:
        # Zero-dark control still implements a real, conjugate-pair native code.
        B=np.eye(F,max(widths));proof={'isometry_error':0.}
    U=C@B
    rng=np.random.default_rng(seed)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(n,3))
    field=np.concatenate([U[:,:d]@x[offsets[j]:offsets[j+1]] for j,d in enumerate(widths)])
    time=np.arange(F//lanes)
    premade=[]
    for a in range(lanes):
        f=np.arange(a,F,lanes)
        idlers=np.arange(2*F-1)[:,None]-f
        valid=(idlers>=0)&(idlers<F)
        premade.append((a,f,idlers.clip(0,F-1),valid,np.exp(2j*np.pi*np.outer(time,f)/F)))
    layers=[]
    for layer in range(2):
        den=err=outside=0.
        new=np.zeros_like(field);target=np.zeros_like(x)
        for b,od in enumerate(widths):
            for j,idim in enumerate(widths):
                W=rng.normal(size=(od,idim))/np.sqrt(n)
                branch=U[:,:od]@W@U[:,:idim].T
                check=np.zeros_like(branch)
                for a,f,idler,valid,D in premade:
                    coeff=np.where(valid,branch[idler,f],0.)
                    # Physical mask for each partition and visit; the return advances T/F.
                    hmask=np.fft.fft(coeff,axis=1)/len(time)*np.exp(-2j*np.pi*a*time/F)
                    mixed=hmask@D
                    check[:,f]=mixed[np.arange(F)[:,None]+f,np.arange(len(f))]
                    outside=max(outside,float(np.max(abs(mixed[~valid]))))
                ideal=U[:,:od]@W
                den+=np.linalg.norm(ideal)**2
                err+=np.linalg.norm(check@U[:,:idim].conj()-ideal)**2
                new[b*F:(b+1)*F]+=check@field[j*F:(j+1)*F].conj()
                target[offsets[b]:offsets[b+1]]+=W@x[offsets[j]:offsets[j+1]]
        field=new
        x=target
        target_field=np.concatenate([U[:,:d]@x[offsets[j]:offsets[j+1]] for j,d in enumerate(widths)])
        layers.append(dict(relative_all_logical_column_error=math.sqrt(err/den),maximum_raw_exterior_amplitude=outside,
                           accumulated_relative_native_field_error_three_vectors=float(np.linalg.norm(field-target_field)/np.linalg.norm(target_field))))
    if max(max(s.values()) for s in layers)>1e-9:
        raise ValueError(layers)
    return dict(n=n,rails=h,native_coordinates_per_rail=widths,physical_teeth=F,sorter=lanes,pitch=r['pitch'],
                dark_slots=r['reserved_slots'],isometry_residual=proof['isometry_error'],seed=seed,
                independent_dense_weights_per_layer=n*n,layers=layers)


def main():
    summary=json.loads((HERE/'shortlist.json').read_text())
    output={}
    for n,r in summary.items():
        for name in ('min_area','density','weak_pump_gate_seed','no_dark_min_area'):
            output[n+'-'+name]=test(r['choices'][name])
    (HERE/'ideal-cascade.json').write_text(json.dumps(output,indent=2)+'\n')
    print('Verified',len(output),'geometry finalists with two independent full matrices each.')


if __name__=='__main__':
    main()
