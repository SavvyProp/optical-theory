"""Damped Gauss–Newton factorization, with a branch that penalizes growth of the tap norms."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve,logm,expm
from hankel_product_viability import initial_factors


def fit(w,depth,seed,iterations,continuation=False):
    n=len(w); nm=2*n-1; ij=np.add.outer(np.arange(n),np.arange(n))
    count=np.sqrt(np.bincount(ij.ravel()))
    taps=initial_factors(seed,width=n,depth=depth)['perturbed']
    norm=np.linalg.norm(w)
    damping=.09
    evaluations=0
    def product(h):
        a=np.eye(n)
        for factor in h: a=factor[ij]@a
        return a
    def balance(h):
        norms=np.linalg.norm(h,axis=1)
        return h*np.exp(np.mean(np.log(norms)))/norms[:,None]
    progress=1.
    if continuation:
        u,s,vh=np.linalg.svd(w)
        wanted=np.linalg.slogdet(w)[0]
        for trial in range(100):
            taps=initial_factors(seed+trial,width=n,depth=depth)['orthogonal']
            original=product(taps)
            if np.linalg.slogdet(original)[0]==wanted: break
        else: raise ArithmeticError('Could not match determinant signs')
        generator=logm((u@vh)@original.T)
        if np.max(np.abs(generator.imag))>1e-6: raise ArithmeticError('Complex log on real pair')
        skew=(generator.real-generator.real.T)/2
        def goal(t):
            return expm(skew*t)@original@(vh.T*(s**t))@vh
        progress=.125
    for it in range(iterations):
        mats=taps[:,ij]
        before=[np.eye(n)]
        for mat in mats: before.append(mat@before[-1])
        target=goal(progress) if continuation else w
        err=target-before[-1]
        rms=np.linalg.norm(err)/norm
        if rms < max(5e-4,.0015*(progress<1)):
            if progress>=1: break
            progress=min(1.,progress+.125)
            target=goal(progress)
            err=target-before[-1]; rms=np.linalg.norm(err)/norm
        jac=np.empty((n*n,depth*nm))
        left=np.eye(n)
        for j in reversed(range(depth)):
            fa=np.fft.rfft(left,n=2*n,axis=1)
            fb=np.fft.rfft(before[j],n=2*n,axis=0).T
            jc=np.fft.irfft(fa[:,None,:]*fb[None,:,:],n=2*n,axis=-1)[:,:,:nm]
            jac[:,j*nm:(j+1)*nm]=jc.reshape(n*n,nm)/count
            left=left@mats[j]
        kernel=jac@jac.T
        kernel.flat[::n*n+1]+=damping
        dz=(jac.T@cho_solve(cho_factor(kernel,check_finite=False),err.ravel(),check_finite=False)).reshape(depth,nm)/count
        best=rms
        for t in (1,.5,.25,.125,.0625):
            trial=balance(taps+t*dz)
            new=np.linalg.norm(product(trial)-target)/norm
            evaluations+=1
            if new<best:
                taps=trial;best=new
                damping=max(1e-6,damping*(.72 if t==1 else 1.12));break
        if best==rms: damping=min(1e5,damping*3.5)
    a=np.eye(n); peak=0
    for mat in taps[:,ij]:
        a=mat@a;peak=max(peak,np.linalg.norm(a,2))
    return taps,dict(ideal_program_relative_rms=float(np.linalg.norm(a-w)/norm),iterations=it+1,continuation_fraction=progress,
                 evaluations=evaluations,peak_prefix_operator_norm=float(peak),
                 largest_tap=float(np.max(np.abs(taps))),gauge_balanced_tap_norm=float(np.linalg.norm(taps[0])))
