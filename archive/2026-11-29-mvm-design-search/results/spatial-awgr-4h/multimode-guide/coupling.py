"""Two spatial inputs and two idlers interact in one laterally multimode nonlinear guide."""
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import sys
import math
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'intermodal'))
from guide import mode,ng,shape,EPS0,C,L_LOW,L_HIGH

@lru_cache(maxsize=1000)
def geometry(width,height,etch):
    low=[mode(L_LOW,width,height,etch,j) for j in range(5)]
    if low[3] is None or low[4] is not None:return None
    hi_indices=[j for j in (1,3,5,7,9) if mode(L_HIGH,width,height,etch,j) is not None]
    if len(hi_indices)<2:return None
    lows=[a[0][0] for a in low[:4]]
    highs=[mode(L_HIGH,width,height,etch,j)[0][0] for j in hi_indices]
    xx=np.linspace(-10.,10.,800);yy=np.linspace(-4.,4.,400)
    ly=shape(yy,low[0][1],False);hy=shape(yy,mode(L_HIGH,width,height,etch,hi_indices[0])[1],False)
    vy=np.trapezoid(ly*ly*hy*(abs(yy)<=height/2),yy)
    lf=[shape(xx,a[0],j%2) for j,a in enumerate(low[:4])]
    hf=[shape(xx,mode(L_HIGH,width,height,etch,j)[0],True) for j in hi_indices]
    pairs=[(i,a) for i in (1,3) for a in (0,2)]
    h0=mode(L_HIGH,width,height,etch,hi_indices[0])
    fac=math.sqrt(2*(2*np.pi*C/(L_HIGH*1e-6))**2/(EPS0*C**3))*25e-12*1e6*.01
    overlap=np.empty((4,len(highs)));dk=np.empty_like(overlap)
    ds=np.empty_like(overlap);di=np.empty_like(overlap)
    try:
        low_group=[ng(L_LOW,width,height,etch,j) for j in range(4)]
        high_group=[ng(L_HIGH,width,height,etch,j) for j in hi_indices]
    except ValueError:
        return None  # A supported mode at the carrier can cut off inside its data band.
    for row,(i,a) in enumerate(pairs):
        for hh,(hi,nhi) in enumerate(zip(hf,highs)):
            ox=np.trapezoid(lf[i]*lf[a]*hi*(abs(xx)<=width/2),xx)
            overlap[row,hh]=fac*ox*vy/math.sqrt(nhi*lows[a]*lows[i])
            dk[row,hh]=2*np.pi*1000*(nhi/L_HIGH-(lows[a]+lows[i])/L_LOW)
            ds[row,hh]=(high_group[hh]-low_group[a])/.299792458
            di[row,hh]=(high_group[hh]-low_group[i])/.299792458
    return dict(overlap=overlap,dk=dk,ds=ds,di=di,high_modes=hi_indices,
                geometry=[width,height,etch],low_modes=[0,1,2,3])

def design(g,L,seed,intcode):
    # Assign each mode-pair a peak. Repeated high modes can supply distinct
    # spatial channels when two modal phase exposures furnish the missing rank.
    H=len(g['high_modes']);A=abs(g['overlap'])
    rng=np.random.default_rng(seed)
    if H>=4 and intcode==1:
        perm=max(permutations(range(H),4),key=lambda p:np.sum(np.log(1e-9+A[np.arange(4),p])))
    elif intcode==2:
        perm=tuple(np.argmax(A,axis=1))
    else:
        perm=tuple(rng.choice(H,size=4,replace=H<4))
    dk=g['dk'][np.arange(4),perm];ph=rng.uniform(0,2*np.pi,4)
    # Dimensioned domain-inversion waveform, center-referenced piecewise cells.
    # Restrict the shortest randomized lithographic domain by grid projection.
    dz=.00025;cells=math.ceil(L/dz);dz=L/cells
    z=(np.arange(cells)+.5)*dz-L/2
    d=np.sign(np.cos(dk[None,:]*z[:,None]+ph).sum(axis=1))
    # Integrate on a zero-padded Fourier grid; no independent transfer knobs
    # are granted to individual mode pairs after the grating is chosen.
    size=1<<(4*cells-1).bit_length()
    axis=np.fft.fftfreq(size,d=dz)*2*np.pi
    res=np.fft.fft(d,size)/cells*np.sinc(axis*dz/(2*np.pi))*np.exp(1j*axis*(L-dz)/2)
    order=np.argsort(axis);axis=axis[order];res=res[order]
    return axis,res,perm,ph

def chart(g,L,pitch,k,temporal,seed,intcode,loss,probed=False):
    axis,H,perm,phase=design(g,L,seed,intcode)
    bins=(np.arange(k)-(k-1)/2)*pitch/1000
    mismatch=g['dk'][None,None]+2*np.pi*(bins[None,:,None,None]*g['ds'][None,None]+bins[:,None,None,None]*g['di'][None,None])
    # d(z) is real. A frequency at the opposite sign has conjugate amplitude.
    transfer=np.interp(mismatch,axis,H.real)+1j*np.interp(mismatch,axis,H.imag)
    coupling=transfer*g['overlap'][None,None]*(L/10)*math.sqrt(pitch/4000)
    if temporal>1:
        # Alternate a source-even-mode-only pi phase. All four idlers retain
        # their common phase. Every exposure also needs K frequency-phase orders.
        signs=np.array([1,-1,1,-1])[:,None]
        operator=np.concatenate([coupling,coupling*signs],axis=-1)
    else:operator=coupling
    if operator.shape[-1]<4:return None
    U,sv,V=np.linalg.svd(operator,full_matrices=False)
    tiny=np.max(sv,axis=-1)/np.maximum(np.min(sv,axis=-1),1e-30)
    # sigma in sqrt(1/pJ); average independent two-by-two coefficient energy.
    # Fourier synthesis over K input-tooth phase orders makes the full matrix.
    inv=np.mean(np.sum(1/np.maximum(sv,1e-15)**2,axis=-1)/4)
    raw=1/inv
    visits=k*temporal;mul=10**(-loss*visits/10)
    row=dict(length_mm=L,teeth=k,width=2*k,pump_teeth=2*k-1,high_modes=g['high_modes'],modal_exposures=temporal,
          guide_traversals=visits,independent_macs_per_guide_traversal=(2*k)**2/visits,physical_nonlinear_guides=1,
          native_modes=2,full_real_coefficients=4*k*k,spatial_assignment=list(map(int,perm)),
          poling_phases=phase.tolist(),poling_grid_um=.25,pitch_ghz=pitch,passive_loss_each_visit_db=loss,
          geometric_min_singular_value=float(np.min(sv)),worst_condition=float(np.max(tiny)),
          effective_slope_per_pj=raw,loss_adjusted_slope_per_pj=raw*mul,geometry_um=g['geometry'])
    if probed:
        rng=np.random.default_rng(seed+419);W=rng.normal(size=(2*k,2*k))
        W/=np.linalg.norm(W,axis=1,keepdims=True)
        blocks=W.reshape(2,k,2,k).transpose(1,3,0,2).reshape(k,k,4)
        # Solve the four desired physical mode-pair entries at each native
        # frequency pair. A zero vector on exterior output bins uses zero pump
        # coefficients before the Fourier input-phase transform.
        sol=np.einsum('...ij,...j->...i',np.linalg.pinv(operator,rcond=1e-12),blocks)
        q=np.arange(2*k-1);j=np.arange(k);i=q[:,None]-j
        tab=np.where(((i>=0)&(i<k))[...,None],sol[i.clip(0,k-1),j,:],0)
        pumps=np.fft.fft(tab,axis=1)/k
        reconstructed=np.einsum('ijra,ija->ijr',operator,np.fft.ifft(pumps,axis=1)[np.arange(k)[:,None]+j,j]*k).reshape(k,k,2,2).transpose(2,0,3,1).reshape(2*k,2*k)
        row['ideal_all_input_basis_relative_error']=np.linalg.norm(reconstructed-W)/np.linalg.norm(W)
        row['source_energy_by_sum_mode']=np.sum(abs(pumps)**2,axis=(0,1)).tolist()
    return row
