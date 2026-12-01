"""Precision of supplied signed-real or complex pump coefficients, on actual compiled programs."""
import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np


def quantize(program,bits,mode,fixed_bound):
    if bits is None:
        return program
    if not 2<=bits<=24:
        raise ValueError("Use 2 through 24 signed pump bits")
    max_component = np.maximum(abs(program.real),abs(program.imag))
    if mode=="fixed":
        rail = fixed_bound
    elif mode=="matrix":
        rail = max(float(np.max(max_component)),1e-30)
    elif mode=="packet":
        rail = np.maximum(np.max(max_component,axis=-1,keepdims=True),1e-30)
    else:
        raise ValueError(mode)
    # Sign-symmetric midtread. Zero is exact; one bit pattern is unused.
    top = 2**(bits-1)-1
    def part(x):
        return np.rint(np.clip(x/rail,-1,1)*top)*rail/top
    return part(program.real)+1j*part(program.imag) if np.iscomplexobj(program) else part(program)


def staged(program,transmission,bits,mode,bound):
    # Quantize at the pump delivery ports, including loss pre-emphasis.
    scale = np.broadcast_to(1/np.sqrt(transmission),program.shape[:-1])[...,None]
    return quantize(program*scale,bits,mode,bound*np.max(scale))/scale


def reconstruct(pumps,rotations,signs,width,cyclic,output_signs):
    n = width
    row,col = np.indices((n,n))
    indices = (row-col)%n if cyclic else n-1+row-col
    wrap = np.where(col>row,-1.,1.) if cyclic else 1.
    target = np.empty((128,128))
    slots = n//2
    for cs in range(128//n):
        for rs in range(128//n):
            p = pumps[cs,rs*slots:(rs+1)*slots]
            tile = np.sum((rotations[:,row]*p[:,indices]).real,axis=0)*wrap
            target[rs*n:(rs+1)*n,cs*n:(cs+1)*n] = tile
    return target*signs*output_signs[:,None]


def audit(seed):
    from optimization_workload import dense_case
    from search_hankel import mask_schedule, _program_for
    rows = []
    for n,encoding in [(128,"direct row"),(64,"full-output Hankel"),(128,"wrapped")]:
        cyclic = encoding=="wrapped"
        cfg = dict(width=n,reuse=32,stages=8,carry=16,rate=1.,slope=4.,cyclic=cyclic)
        schedule = mask_schedule(cfg)
        trans = np.tile(schedule["path_transmission"]*schedule["idler_suffix"],2)
        matrices = [dense_case(seed,i)[0] for i in range(8)]
        for mode in ("fixed","matrix","packet"):
            for bits in (6,8,10,12):
                errors = []
                for w in matrices:
                    if encoding=="direct row":
                        actual = quantize(w,bits,mode,1.)
                    else:
                        p,rotation,sign = _program_for(w,n,cfg,schedule)
                        np.testing.assert_allclose(reconstruct(p,rotation,sign,n,cyclic,np.ones(128)),w,atol=1e-11)
                        q = staged(p,trans,bits,mode,2.)
                        actual = reconstruct(q,rotation,sign,n,cyclic,np.ones(128))
                    errors.append(np.linalg.norm(actual-w)/np.linalg.norm(w))
                rows.append(dict(encoding=encoding,width=n,range_policy=mode,bits=bits,
                                 isotropic_field_error=float(np.sqrt(np.mean(np.square(errors)))),
                                 worst_matrix_error=float(max(errors))))
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=1837429)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    table = json.dumps(audit(args.seed),indent=2)+"\n"
    if args.output:
        args.output.write_text(table)
    else:
        print(table)
