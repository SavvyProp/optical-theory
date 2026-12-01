"""Whole-basis complex optical check of single-parity DFG and row quadrature projection."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import replay


def native_port():
    teeth=132
    pair=replay.tile.wave.pair_code(teeth,"flat")
    settings=SimpleNamespace(k=teeth,hermitian=True,T=1000/24,logical_to_teeth=pair)
    basis,_=replay.tile.wave.native_basis(settings,128,4.5,"raised-cosine-4")
    return pair@basis


def run(balanced=False):
    port=native_port()
    f,width=port.shape
    rails=8
    visits=f//2
    mask_teeth=np.arange(-2,2*f+1)
    output=np.arange(f)
    ports=[]
    for parity in range(2):
        active=np.arange(parity,f,2)
        pairs=mask_teeth[:,None]-active[None,:]
        inside=(pairs>=0)&(pairs<f)
        fourier=np.exp(2j*np.pi*active[:,None]*np.arange(visits)/f)
        if not np.allclose(fourier.conj().T@fourier/visits,np.eye(visits),atol=1e-12):
            raise ValueError("The retained parity has an incomplete Fourier basis.")
        ports.append((active,pairs,inside,fourier))
    reports=[]
    operators=[]
    targets=[]
    gradient_checks=[]
    for stage in range(2):
        rng=np.random.default_rng(719121+stage)
        w=rng.normal(size=(rails*width,rails*width))
        w/=np.linalg.norm(w,axis=1,keepdims=True)
        effective=np.zeros_like(w,dtype=complex)
        target_energy=raw_error=finite_error=exterior=ideal_full=0.
        for bo in range(rails):
            rows=slice(bo*width,(bo+1)*width)
            for bi in range(rails):
                parity=(bo+bi)%2 if balanced else 0
                active,pairs,inside,fourier=ports[parity]
                cols=slice(bi*width,(bi+1)*width)
                block=w[rows,cols]
                exact=port@block
                operator=exact@port.T
                desired=np.where(inside,operator[pairs.clip(0,f-1),active],0.)
                # Each pump sample controls one antidiagonal. There are 66
                # independent complex coefficients, including exterior zeros.
                masks=desired@fourier.conj()/visits
                actual=masks@fourier.T
                exterior+=float(np.sum(abs(actual[~inside])**2))
                ideal_full+=float(np.sum(abs(desired)**2))
                index=output[:,None]+active[None,:]-mask_teeth[0]
                selected=actual[index,np.arange(visits)]
                precursor=2*selected@port[active].conj()
                image=precursor[::-1].conj()
                decoded=(precursor+image)/2
                quadrature=(precursor-image)/2
                raw_error+=float(np.sum(abs(decoded-exact)**2))
                # A degenerate high-gain PSA suppresses the normalized
                # orthogonal quadrature by 1/G_power.
                finite_error+=float(np.sum(abs(decoded+quadrature*10**(-46/10)-exact)**2))
                target_energy+=float(np.sum(abs(exact)**2))
                effective[rows,cols]=port.conj().T@decoded
                if bo==0 and (bi==0 or (balanced and bi==1)):
                    x=rng.normal(size=width)
                    error=rng.normal(size=width)
                    xport=port@x
                    gport=port@error
                    trial=rng.normal(size=masks.shape)+1j*rng.normal(size=masks.shape)
                    changes=trial@fourier.T
                    change=2*changes[index,np.arange(visits)]@xport[active].conj()
                    directional=np.vdot(gport,(change+change[::-1].conj())/2).real
                    sfg_terms=np.where(inside,gport[pairs.clip(0,f-1)]*xport[active],0.)
                    gradient=2*sfg_terms@fourier.conj()
                    dual=float(np.vdot(gradient,trial).real)
                    # Reusing the actual SFG sum as a programmed additive
                    # update is a separate check from its directional
                    # derivative. Use its Fourier normalization and read the
                    # changed masks back on every basis vector of this tile.
                    delta=(gradient/(2*visits))@fourier.T
                    delta_coeff=delta[index,np.arange(visits)]
                    update=2*delta_coeff@port[active].conj()
                    native_update=(update+update[::-1].conj())/2
                    exact_update=port@np.outer(error,x)
                    reverse=np.zeros(f,complex)
                    reverse[active]=2*selected.T@gport.conj()
                    real_reverse=port.conj().T@((reverse+reverse[::-1].conj())/2)
                    gradient_checks.append(dict(
                        parity=parity,pump_directional_derivative_relative_error=float(abs(directional-dual)/max(1.,abs(dual))),
                        direct_SFG_rank_one_update_readback_error=float(np.linalg.norm(native_update-exact_update)/np.linalg.norm(exact_update)),
                        input_adjoint_relative_error=float(np.linalg.norm(real_reverse-block.T@error)/np.linalg.norm(block.T@error))))
        operators.append(effective)
        targets.append(w)
        reports.append(dict(basis_inputs=1024,input_output_native_width=1024,
                            optical_relative_frobenius_error=float(np.sqrt(raw_error/target_energy)),
                            finite_46dB_ideal_PSA_relative_error=float(np.sqrt(finite_error/target_energy)),
                            largest_logical_entry_error=float(np.max(abs(effective-w))),
                            normalized_exterior_amplitude=float(np.sqrt(exterior/ideal_full))))
    cascade_reference=targets[1]@targets[0]
    cascade_error=np.linalg.norm(operators[1]@operators[0]-cascade_reference)/np.linalg.norm(cascade_reference)
    result=dict(balanced_parity=balanced,two_distinct_dense_matrices=reports,ideal_cascade_relative_error=float(cascade_error),
                ideal_gradient_checks_one_tile_per_matrix=gradient_checks,
                star_ports_per_row=8,retained_matrix_guides=64,visit_count=66,pump_addresses=len(mask_teeth),
                retained_physical_input_teeth_per_rail=len(active),total_physical_output_teeth_per_rail=f)
    if balanced:
        fanout=np.zeros((rails*rails,2*rails))
        for bo in range(rails):
            for bi in range(rails):
                fanout[bo*rails+bi,2*bi+(bo+bi)%2]=.5
        # The noisy implementation draws one vacuum vector per leaf and
        # subtracts the common mode from each quartet. With a vacuum at the
        # 16 AWGR launches this must leave one vacuum mode per physical DFG.
        complement=np.eye(rails*rails)-fanout@fanout.T
        result["fanout_validation"]=dict(
            awgr_output_ports=2*rails,branches_per_awgr_output=4,guide_inputs=rails*rails,
            isometry_error=float(np.linalg.norm(fanout.T@fanout-np.eye(2*rails))),
            vacuum_covariance_error=float(np.linalg.norm(fanout@fanout.T+complement@complement.T-np.eye(rails*rails))))
    if max(s["optical_relative_frobenius_error"] for s in reports)>1e-11 or cascade_error>1e-11:
        raise ArithmeticError("Full-basis single-parity proof failed.")
    (HERE/("balanced-basis.json" if balanced else "basis.json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--balanced",action="store_true")
    print(run(parser.parse_args().balanced))
