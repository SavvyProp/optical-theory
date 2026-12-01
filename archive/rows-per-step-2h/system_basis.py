"""Check conjugate-pair compilation on all 1,024 input basis vectors.

Uses only frozen port coefficients, two independently drawn real matrices and
the exact undepleted PSA relation. Loaded, noisy finite-guide tests live in
system_replay.py. All real logical columns and all eight dual-rail encodings
are exercised without a Monte Carlo estimate.
"""
import json
from pathlib import Path

import numpy as np

from system_replay import HERE, archive, carrier_map, masks, PORT, RAILS, F, D, N


def evaluate(seed=3093307):
    rng=np.random.default_rng(seed)
    input_code=np.asarray(PORT.conj())
    conjugate_error=float(np.max(np.abs(PORT-PORT[::-1].conj())))
    report=dict(seed=seed,port_conjugacy_max=conjugate_error,rows=[])
    for fold in (1,2,4):
        a=int(fold==4)
        for band in ('lower','upper','alternating'):
            anchors, keep=carrier_map(fold,a,True,band)
            analysis=np.vstack((PORT[keep].real,PORT[keep].imag))
            singular=np.linalg.svd(analysis,compute_uv=False)
            restored=[]
            decoded=[]
            finite=[]
            time_errors=[]
            for matrix_seed in (seed,seed+802508):
                w=archive.weight(matrix_seed,0,None)
                table=masks(fold,a,w.reshape(RAILS,D,N),np.ones((RAILS,F)),np.ones(fold),2.,keep)
                selected=np.zeros((RAILS,RAILS,F,D),complex)
                for r in range(RAILS):
                    for o in range(fold):
                        q=anchors+o-a
                        selected[r][:,q,:]=table[r,o][:,anchors,:] @ input_code
                ideal=PORT @ w.reshape(RAILS,D,RAILS,D).transpose(0,2,1,3)
                full=.5*(selected+selected[:,:,::-1,:].conj())
                # Fit each gain exactly once, preserving single-quadrature response.
                differential=1e-4  # exp(-2g), exactly 40 dB PSA field power gain
                finite_gain=.5*((1+differential)*selected+
                                 (1-differential)*selected[:,:,::-1,:].conj())
                as_output=lambda val:val.transpose(0,2,1,3).reshape(RAILS,F,N)
                target=as_output(ideal)
                def worst_column(compare,ref):
                    return float(np.max(np.linalg.norm(compare-ref,axis=(0,1))/
                                        np.linalg.norm(ref,axis=(0,1))))
                restored.append(worst_column(as_output(full),target))
                finite.append(worst_column(as_output(finite_gain),target))
                inverse=np.einsum('kd,rkn->rdn',PORT.conj(),as_output(full)).real
                decoded.append(worst_column(inverse,w.reshape(RAILS,D,N)))
                # Check conjugation around the actual half-integer optical
                # carrier (65.5 pitches). Embed the native word in the real
                # clock's zero guard on either side before measuring the norm.
                logical=rng.normal(size=N)
                z=np.einsum('rkn,n->rk',as_output(selected),logical)
                y=np.einsum('rkn,n->rk',target,logical)
                fs=512; clock=np.arange(fs)/fs
                wav=np.zeros((RAILS,3*fs),complex)
                ref=np.zeros_like(wav)
                raw=np.fft.ifft(z,n=fs,axis=-1)*fs
                wav[:,fs:2*fs]=.5*(raw+np.exp(2j*np.pi*(F-1)*clock)*raw.conj())
                ref[:,fs:2*fs]=np.fft.ifft(y,n=fs,axis=-1)*fs
                time_errors.append(float(np.linalg.norm(wav-ref)/np.linalg.norm(ref)))
            row=dict(fold=fold,mirror_band=band,physical_anchors=len(anchors),rank=int(np.linalg.matrix_rank(analysis)),
                singular_range=[float(singular[-1]),float(singular[0])],native_worst_basis=restored,
                logical_worst_basis=decoded,native_finite_40db_worst_basis=finite,
                three_word_native_wave_rms=time_errors,sampled_matrices=2,basis_columns_per_matrix=N)
            assert row['rank']==D and max(restored+decoded+time_errors)<1e-11
            report['rows'].append(row)
    return report


if __name__=='__main__':
    path=HERE/'replay/mirror-basis.json'
    path.write_text(json.dumps(evaluate(),indent=1)+'\n')
