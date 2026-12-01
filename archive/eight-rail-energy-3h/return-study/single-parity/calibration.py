"""Compile each retained parity jointly with its conjugate image under row-PSA projection."""
import math

import numpy as np
from scipy.linalg import solve

import replay
from stationary import StaticBlock,zero_pump
from walk_program import Emission


def inverse_mask(mat,rhs,ridge):
    if not ridge:
        return np.linalg.solve(mat,rhs)
    # Dimensionless regularization relative to the largest observed row
    # transfer. Price the changed launch and any remaining error in replay.
    scale=ridge*np.max(np.linalg.norm(mat,axis=1))
    gram=mat.conj().T@mat
    gram.flat[::len(gram)+1]+=scale**2
    return solve(gram,mat.conj().T@rhs,assume_a="pos",check_finite=False)


def solve_pair(left,right,target,center,ridge):
    if center:
        # Only F/2 representative complex constraints at the central
        # antidiagonal. Its mirror pump is the conjugate of the same unknown.
        a=(left+right)[::2]
        b=(1j*(left-right))[::2]
        rhs=target[::2]
        mat=np.block([[a.real,b.real],[a.imag,b.imag]])
        solution=inverse_mask(mat,np.r_[rhs.real,rhs.imag],ridge)
        real,imag=np.split(solution,2)
        z=real+1j*imag
        return z,z
    solution=inverse_mask(np.concatenate([left,right],axis=1),target,ridge)
    x,y=np.split(solution,2)
    return x,y.conj()


def compile_half(op,w,stop_after_first_tile=False):
    if op.L!=2 or op.f!=132:
        raise ValueError("The half-parity calibration expects 132 teeth and a two-way input splitter.")
    if not np.allclose(op.chirp,1):
        raise ValueError("The native Hermitian port requires zero extra chirp.")
    h,f,v,fs=op.h,op.f,op.passes,op.FS
    parities=np.indices((h,h)).sum(axis=0)%2 if op.balanced_parity else np.zeros((h,h),int)
    kept=(np.arange(2)==parities[:,:,None]).reshape(h,2*h)
    op.star_phase[~kept]=0.
    # The archived calibration contains the physical 16-way row star and
    # each parity's original 8-way fanout. Incorporate both changes here.
    # At runtime ingress handles the fanout and the star only the 8:1 sum.
    op.star_phase[kept]*=2 if op.balanced_parity else math.sqrt(2)
    z=op.grid
    u=op.pump_u
    keep=u%fs
    exterior=np.ones(fs,dtype=bool)
    exterior[keep]=False
    r=u[:,None]-z
    inside=(r>=0)&(r<f)
    rr=r.clip(0,f-1)
    surf=replay.pair_transfer(op,z[None,:],rr)
    if np.min(abs(surf[inside]))<.01:
        raise ValueError("Active material conversion is too close to a zero.")
    terminal=np.where(inside,surf*op.out_native_h[rr],1.)
    ridge=op.c.get("projection_mask_ridge",0.)
    if ridge:
        # Exterior amplitudes at the output of the continuous optical filter
        # contribute only their measured/specified transfer to the objective.
        # Both members of each conjugate pair are evaluated independently.
        response=op.out_h[(r*op.span)%op.ns]
        surface=replay.pair_transfer(op,z[None,:],r)
        terminal=np.where(inside,terminal,response*surface)
    op.pumps=np.zeros((v,op.sites,op.ns),complex)
    op.walk_audit=[]
    op.fit_history=[]
    carrier=np.exp(2j*np.pi*(f-1)*op.samp)[:,None]
    def project_field(y):
        return .5*(y+carrier*y[:,::-1].conj())
    def project_pump(x):
        spec=np.fft.fft(x,axis=0)
        spec[exterior]=0.
        spec[:,inactive]=0.
        return np.fft.ifft(spec,axis=0)
    power=0.
    for bo in range(h):
        for bi in range(h):
            parity=parities[bo,bi]
            active=np.arange(parity,2*v,2)
            inactive=np.arange(1-parity,2*v,2)
            block=StaticBlock(op,bi,bo)
            local=w[bo*f:(bo+1)*f,bi*f:(bi+1)*f].astype(complex,copy=True)
            if op.c["isolation_db"]<150 or op.terminal_eps>1e-7:
                leak=zero_pump(op,bi,bo)
                local[z,z]-=(leak+leak[::-1].conj())/2
            target=np.where(inside,local[rr,z],0.)
            const=block.A[:,active]
            nominal=terminal[:,:,None]*const[None,:,:]
            physical=nominal
            if op.has_curve or np.any(block.ids[active]):
                site=block.site[active]
                sg=np.exp(1j*op.return_curvature(z,True)[site].T*block.visit[active])
                physical=nominal.copy()
                for a,pmode in enumerate(u):
                    ig=np.exp(-1j*op.return_curvature(r[a],False)[site].T*block.remaining[active])
                    timing=np.exp(-2j*np.pi*(pmode-(f-1))*block.ids[active])
                    physical[a]*=sg*ig*timing
            spectrum=np.zeros((fs,2*v),complex)
            num=den=0.
            for a in range((len(u)+1)//2):
                b=len(u)-1-a
                left=nominal[a]
                right=nominal[b,::-1].conj()
                za,zb=solve_pair(left,right,2*target[a],a==b,ridge)
                spectrum[keep[a],active]=za
                spectrum[keep[b],active]=zb
                res=.5*(left@za+right@zb.conj())-target[a]
                num+=np.vdot(res,res).real
                den+=np.vdot(target[a],target[a]).real
            time=np.fft.ifft(spectrum,axis=0)*fs
            prior=time.copy()
            emission=Emission(op)
            # The finite waveform sees the complex material response between
            # the actual guide facets, including phase and loss outside the
            # native output passband. This also makes its adjoint consistent.
            emission.h=op.out_h[:,None]*replay.pair_transfer(op,z[None,:],op.freq[:,None])
            goal=emission.target(local)
            def forward(cur):
                return project_field(emission.forward(block.apply(cur)))
            def adjoint(cur):
                return project_pump(block.apply(emission.backward(project_field(cur)),True))
            residual=goal-forward(time)
            grad=adjoint(residual)
            direct=grad.copy()
            gn=np.vdot(grad,grad).real
            reg=op.c["fit_reg"]
            for _ in range(op.c["fit_steps"]):
                delta=forward(direct)
                denom=np.vdot(delta,delta).real+reg*np.vdot(direct,direct).real
                if denom<1e-22:
                    break
                alpha=gn/denom
                time+=alpha*direct
                residual-=alpha*delta
                grad=adjoint(residual)-reg*(time-prior)
                next_gn=np.vdot(grad,grad).real
                direct=grad+(next_gn/max(gn,1e-22))*direct
                gn=next_gn
            spectrum=np.fft.fft(time,axis=0)/fs
            if physical is not nominal:
                for a in range((len(u)+1)//2):
                    b=len(u)-1-a
                    za=spectrum[keep[a],active]
                    zb=spectrum[keep[b],active]
                    fit_target=nominal[a]@za+nominal[b,::-1].conj()@zb.conj()
                    za,zb=solve_pair(physical[a],physical[b,::-1].conj(),fit_target,a==b,ridge)
                    spectrum[keep[a],active]=za
                    spectrum[keep[b],active]=zb
            spectrum[exterior]=0.
            spectrum[:,inactive]=0.
            time=np.fft.ifft(spectrum,axis=0)*fs*math.sqrt(2)/(math.sqrt(op.gain)*op.port**2)
            op.pumps[block.visit,block.site,op.sl]=time.T
            cost=np.vdot(time,time).real/fs
            power+=cost
            fit=np.linalg.norm(residual)/max(1.e-20,np.linalg.norm(goal))
            op.fit_history.append(float(fit))
            op.walk_audit.append(dict(input_bank=bi,output_bank=bo,
                all_basis_and_exterior_residual=float(math.sqrt(num/max(den,1e-30))),
                finite_gate_projected_calibration_error=float(fit),finite_pump_power=float(cost)))
            if stop_after_first_tile:
                actual=np.einsum("azv,av->az",physical,spectrum[keep][:,active])
                actual=(actual+actual[::-1,::-1].conj())/2
                native_error=np.linalg.norm((actual-target)[inside])/np.linalg.norm(target[inside])
                spill=np.linalg.norm(actual[~inside])/np.linalg.norm(target[inside])
                return dict(op.walk_audit[-1],relative_mask_ridge=ridge,iterations=op.c["fit_steps"],
                            fit_regularizer=op.c["fit_reg"],static_native_residual_after_gate_fit=float(native_error),
                            static_exterior_post_filter_norm=float(spill),pretrim_single_tile_launch_pj=cost/op.slope,
                            smallest_inband_facet_transfer=float(np.min(abs(surf[inside]))))
    if op.balanced_parity:
        op.star_phase[kept]/=math.sqrt(2)
    op.total_launch_optical_pj=power/op.slope
