"""Direct native DFG topology checks, weighted compiler and finite-drive screening.

Run with the project NumPy Python and OPENBLAS_NUM_THREADS=1.
"""
import argparse
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).parent
N = 64
REFERENCE_SLOPE = .008
DATA_HOP_DB = .4
IDLER_HOP_DB = .5
PUMP_WALL = .25
AMP_WALL = .10
PHOTON_PJ = 6.62607015e-34 * 299792458 / 1.54e-6 * 1e12


def matrix(rng, n):
    a = rng.normal(size=(n, n))
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def relative(a, b):
    return float(np.linalg.norm(a-b) / np.linalg.norm(b))


def sample_phase(orders, j, n):
    return np.exp(-2j*np.pi*np.outer(j,orders)/n)


def fit_masks(w, visits, weighted=False):
    """Independent rectangular constrained least squares on each antidiagonal."""
    n = len(w)
    masks = np.zeros((n, 2*n-1), dtype=complex)
    visits_index = np.arange(n) % visits
    inverse_power = 10**((DATA_HOP_DB*visits_index + IDLER_HOP_DB*(visits-1-visits_index))/10)
    inverse_field = np.sqrt(inverse_power)
    effective_gain = 1/inverse_field if weighted else np.ones(n)
    for q in range(2*n-1):
        j = np.arange(max(0, q-n+1), min(n, q+1))
        fourier = sample_phase(np.arange(n), j, n)
        a = fourier * effective_gain
        pumps = a.conj().T @ np.linalg.solve(a @ a.conj().T, w[q-j,j])
        masks[:,q] = pumps * effective_gain * inverse_field
    return masks, inverse_field


def check(n, seed):
    rng=np.random.default_rng(seed)
    w=matrix(rng,n)
    y=rng.normal(size=(11,n))
    layers={}
    for name, lanes, out_rails in [('ordinary',2,2),('reciprocal',4,4),('common_idler',4,2)]:
        visits=n//lanes
        p, inverse=fit_masks(w,visits,weighted=True)
        p0, _=fit_masks(w,visits)
        k,j=np.indices((n,n))
        phases=sample_phase(np.arange(n),np.arange(n),n).T
        direct=np.sum((p/inverse[:,None])[:,k+j]*phases[:,None,:],axis=0)
        assert relative(direct,w)<1e-11
        # Two full 40-ps Fourier periods for guards. Data replication costs 1/2
        # of input power; pump energy is twice the single-period integral.
        numerator=4*lanes*out_rails*np.sum(abs(p)**2)
        layers[name]=dict(visits=visits, data_rails=lanes, idler_rails=out_rails,
                physical_nonlinear_guides=2, physical_pump_rails=lanes,
                native_pump_teeth=2*n-1, span_thz=(2*n-2)*.025,
                basis_relative=relative(direct,w), blind_relative=relative(y@direct.T,y@w.T),
                optimum_weighted_over_zero_padded_energy=float(np.sum(abs(p)**2)/np.sum(abs(p0)**2)),
                native_incident_pj_times_slope_times_port_amp_power_gain=float(numerator))
    # Even orders make the LS subspace conjugation-invariant and maximally
    # spread around the Fourier circle. General fixed phase ramps cannot
    # span all real vectors on the central antidiagonal when d<n.
    approx=np.zeros_like(w,dtype=complex)
    subset=np.arange(0,n,2)
    for q in range(2*n-1):
        j=np.arange(max(0,q-n+1),min(n,q+1))
        f=sample_phase(subset,j,n)
        approx[q-j,j] = f @ np.linalg.lstsq(f,w[q-j,j],rcond=1.e-10)[0]
    return dict(seed=seed, weak_layers=layers,
                scalar_half_orders_relative=relative(approx,w),
                fixed_subspace_iid_expected_squared_error_lower_bound=.25)


def op_step(a, b, pump):
    """Exact undepleted nondegenerate parametric evolution with a shared idler.

    a shape (data modes, vectors, times); b shape (vectors,times). 'pump' is
    dimensionless amplitude in the matched temporal mode.
    """
    tau = np.sqrt(np.sum(abs(pump)**2, axis=0))
    s=np.ones_like(tau)
    c=np.ones_like(tau)*.5
    nz=tau>1.e-10
    s[nz]=np.sinh(tau[nz])/tau[nz]
    c[nz]=2*(np.sinh(.5*tau[nz])/tau[nz])**2
    projected=np.sum(pump[:,None,:]*a.conj(),axis=0)
    new_b=np.cosh(tau)*b+s*projected
    new_a=a+pump[:,None,:]*(s*b.conj()+c*projected.conj())
    return new_a,new_b


def simulate(w,vectors,lanes,out_rails,gain_db,oversample=3,pumps=None):
    n=len(w)
    if n%lanes or lanes%out_rails: raise ValueError('incompatible dimensions')
    visits=n//lanes
    p,inverse=fit_masks(w,visits,weighted=True) if pumps is None else pumps
    gain=10**(gain_db/10)
    normalization=np.sqrt(2*lanes*out_rails/gain)
    spectral=p*normalization
    samples=n*oversample
    # A full second packet covers the maximum accumulated shift. The initial
    # static Fourier ramp on each directional/data lane is a linear delay
    # relative to a correspondingly timed launch and idler extraction.
    spectral_modes=np.arange(n)
    modes_per_idler=lanes//out_rails
    y=np.zeros((len(vectors),n),complex)
    full_power=0.
    for group in range(out_rails):
        rails=np.arange(group*modes_per_idler,(group+1)*modes_per_idler)
        orders=rails*visits
        phases=np.exp(2j*np.pi*orders[:,None]*spectral_modes/n)
        field=np.fft.ifft(vectors[None,:,:]*phases[:,None,:],n=samples,axis=-1)*samples
        a=np.tile(field,(1,1,2))/np.sqrt(2*lanes)
        b=np.zeros_like(a[0])
        for i in range(visits):
            pump=np.fft.ifft(spectral[orders+i],n=samples,axis=-1)*samples
            a,b=op_step(a,b,np.tile(pump,(1,2)))
            if i+1<visits:
                # Relative advance of data by one 40/N ps bin.
                a=np.pad(a[:,:,oversample:],((0,0),(0,0),(0,oversample)))
                a*=10**(-DATA_HOP_DB/20)
                b*=10**(-IDLER_HOP_DB/20)
        all_bins=np.fft.fft(b[:,:samples],axis=-1)/samples*np.sqrt(gain/out_rails)
        y+=all_bins[:,:n]
        full_power+=np.sum(abs(all_bins)**2)
    delivered=2*np.sum(abs(spectral)**2)/(4*REFERENCE_SLOPE)
    return y, float(delivered)


def sweep_seeds(seeds,outpath):
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        weights=[matrix(rng,N),matrix(rng,N)]
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),size=(24,N))
        for name,lanes,rails in [('ordinary',2,2),('reciprocal',4,4),('common_idler',4,2)]:
            for gain_db in (18,22,25,27.5,30):
                gain=10**(gain_db/10)
                pumps=[fit_masks(w,N//lanes,True) for w in weights]
                y,p1=simulate(weights[0],x,lanes,rails,gain_db,pumps=pumps[0])
                z,p2=simulate(weights[1],y,lanes,rails,gain_db,pumps=pumps[1])
                y0=x@weights[0].T
                z0=y0@weights[1].T
                photons=180000.
                # Conditional archive-style added amplifier noise (1.58*G) at
                # each port. The first noise bank goes through W2. DFG vacuum,
                # depletion, saturated output gain and loop optics are excluded.
                extra=(1.58*(gain-1)/photons)*(np.sum(abs(weights[1])**2)+N)*len(x)
                rms=np.sqrt((np.linalg.norm(z-z0)**2+extra)/np.linalg.norm(z0)**2)
                power_ratio=np.sum(abs(y)**2,axis=1)/np.sum(abs(y0)**2,axis=1)
                amp_e=(1-1/gain)*N*photons*PHOTON_PJ/AMP_WALL*1000/N**2
                rows.append(dict(seed=seed,architecture=name,gain_db=gain_db,columns=len(x),
                        one_stage_det_rms=relative(y,y0), two_stage_det_rms=relative(z,z0),
                        two_stage_rms_with_output_amp_noise_only=float(rms),
                        cold_delivered_weight_pj=(p1+p2)/2, weight_wall_fj_mac_cold=(p1+p2)/2/PUMP_WALL*1000/N**2,
                        amp_wall_fj_mac_unity_brightness=amp_e,
                        min_field_power_db=float(10*np.log10(power_ratio).min()),
                        max_field_power_db=float(10*np.log10(power_ratio).max())))
        outpath.write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--finite',action='store_true')
    ap.add_argument('--seeds',type=int,nargs='+',default=[2017,1999,4831])
    args=ap.parse_args()
    if args.finite: sweep_seeds(args.seeds,OUT/'finite.json')
    else: (OUT/'initial.json').write_text(json.dumps([check(N,s) for s in args.seeds],indent=2)+'\n')
