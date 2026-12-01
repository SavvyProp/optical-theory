"""Broadband quadrature MZI with twice the native-loop walk per visit."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import lu_factor,lu_solve

from basis import native_port

HERE=Path(__file__).resolve().parent


def basis():
    port=native_port()
    n,logical=port.shape
    visits=n//2
    j=np.arange(n)
    p=np.arange(-2,2*n+1)
    z=p[:,None]-j
    valid=(z>=0)&(z<n)
    clipped=z.clip(0,n-1)
    mask_index=(j[:,None]+j[None,:]-p[0])
    fourier=np.exp(2j*np.pi*np.outer(j,np.arange(visits))/visits)
    programs=[]
    for arm in (1,-1):
        # Lossless Mach-Zehnder at quadrature, differential optical group delay T/N.
        transfer=(1+1j*arm*np.exp(-2j*np.pi*(j-(n-1)/2)/n))/2
        left=transfer.conj()[:,None]*fourier
        right=transfer[::-1,None]*fourier[::-1].conj()
        pair_matrix=np.column_stack((left,right))
        central_real=(left+right)[:visits]
        central_imag=(1j*(left-right))[:visits]
        center_matrix=np.block([[central_real.real,central_imag.real],
                                [central_real.imag,central_imag.imag]])
        programs.append((transfer,lu_factor(pair_matrix),lu_factor(center_matrix),
                         float(np.linalg.cond(pair_matrix)),float(np.linalg.cond(center_matrix))))
    stages=[]
    operators=[]
    matrices=[]
    slots=8
    for stage in range(2):
        rng=np.random.default_rng(719121+stage)
        w=rng.normal(size=(slots*logical,slots*logical))
        w/=np.linalg.norm(w,axis=1,keepdims=True)
        operator=np.zeros_like(w,dtype=complex)
        error=energy=0.
        for out in range(slots):
            rr=slice(out*logical,(out+1)*logical)
            for inp in range(slots):
                ii=slice(inp*logical,(inp+1)*logical)
                trans,system,central,_,_=programs[(inp+out)%2]
                desired=port@w[rr,ii]
                target=desired@port.T
                lines=np.where(valid,target[clipped,j],0.)
                masks=np.zeros((len(p),visits),complex)
                middle=len(p)//2
                a,b=np.split(lu_solve(system,2*lines[:middle].T),2)
                masks[:middle]=a.T
                masks[middle+1:]=b.T[::-1].conj()
                rhs=2*lines[middle,:visits]
                c,d=np.split(lu_solve(central,np.r_[rhs.real,rhs.imag]),2)
                masks[middle]=c+1j*d
                actual=(masks@fourier.T)*trans.conj()[None,:]
                precursor=actual[mask_index,j]@port.conj()
                row=.5*(precursor+precursor[::-1].conj())
                operator[rr,ii]=port.conj().T@row
                error+=float(np.sum(abs(row-desired)**2))
                energy+=float(np.sum(abs(desired)**2))
        matrices.append(w)
        operators.append(operator)
        stages.append(float(np.sqrt(error/energy)))
    # Input/output path matrices are allowed to have arbitrary frequency
    # phase references; the optical 2x2 itself must preserve all input power.
    power=sum(np.abs(entry[0])**2 for entry in programs)
    output=dict(real_dimensions=8*logical,visits=visits,physical_input_teeth=n,
                pump_addresses=len(p),quadrature_MZI_power_flatness_error=float(np.max(abs(power-1))),
                paired_antidiagonal_condition=[v[3] for v in programs],
                central_antidiagonal_real_condition=[v[4] for v in programs],
                ideal_complete_basis_rms=stages,
                ideal_two_matrix_cascade_rms=float(np.linalg.norm(operators[1]@operators[0]-matrices[1]@matrices[0])/
                                                    np.linalg.norm(matrices[1]@matrices[0])))
    if max(stages)>1e-11 or output["ideal_two_matrix_cascade_rms"]>1e-11:
        raise ArithmeticError("Full-basis broadband code failed.")
    # For a finite one-period input and an instantaneous row observation,
    # at most 2 real degrees of freedom arrive per nonempty complex visit.
    # A subsequent spectral filter can couple neighboring optical times.
    from native_window import envelope
    T=1000/24
    sample=(np.arange(2048)+.5)/2048
    native=envelope(sample,dict(native_window_ps=4.5,pitch=24.))
    rows=np.exp(2j*np.pi*np.outer(sample,j-(n-1)/2))@port
    row_energy=np.abs(rows)**2
    df=[]
    for start,dup in ((-.5,False),(-.25,False),(0,False),(-.5,True),(0.,True)):
        delays=start+np.arange(visits)/visits
        local=sample[:,None]-delays
        nonempty=((local>=(-1 if dup else 0))&(local<1+1/n))
        active=nonempty.sum(axis=1)
        # Expected row-action residual for isotropic independent real W.
        fraction=np.maximum(0.,1-2*active/logical)
        relative=float(np.sqrt(np.sum(fraction*(native*native)*row_energy.sum(axis=1))/
                               np.sum((native*native)*row_energy.sum(axis=1))))
        df.append(dict(first_relative_delay_periods=start,duplicate_input_period=dup,
                       min_illuminated_visits=int(active.min()),max_illuminated_visits=int(active.max()),
                       no_filter_instantaneous_rank_floor_dense_rms=relative))
    output.update(input_arm_delay_ps=T/n,signal_partial_increment_ps=T/visits,
                  maximum_65_visit_walk_ps=T*(visits-1)/visits,finite_packet_rank_screen=df,
                  finite_screen_scope="Necessary dimensions for direct unfiltered time samples. A dispersive output filter couples adjacent samples. The screen excludes such filtering, finite 267-tooth pump bandwidth and all noise.")
    return output


if __name__=="__main__":
    out=basis()
    (HERE/"short-interferometer.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out)
