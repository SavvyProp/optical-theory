"""Cold, parallel SFG Toeplitz partials with fixed signed receiver wiring."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import svd

HERE = Path(__file__).resolve().parent
N, BRIGHT, T, SEED = 16, 60000, 40., 190019
M = 128
norm = np.linalg.norm
SEEDS = [12112773, 12112774, *range(SEED, SEED + 8)]
SETTINGS = dict(seed=SEED, mask_seed=91, n=N, pitch_GHz=25, frame_ps=1000,
                period_ps=T, brightness_photons_per_unit_squared=BRIGHT,
                evidence="Algebraic rank plus conditional optical simulation; no device data.",
                comparison_seeds=SEEDS[:2], independent_unseen_seeds=SEEDS[2:])


def operands(seed, b, case):
    rng = np.random.default_rng([seed, N])
    w, v = rng.normal(size=(2,N,N))/np.sqrt(N)
    x = rng.uniform(-np.sqrt(3), np.sqrt(3), (b,N))
    if case != 'signed':
        x = (x + 1j*rng.uniform(-np.sqrt(3), np.sqrt(3), x.shape))/np.sqrt(2)
    if case == 'null':
        x -= (x@w[0])[:,None]*w[0]/sum(w[0]**2)
    if case == 'weak':
        x[0] = np.sqrt(N)*np.linalg.svd(w)[2][-1]*(1+1j)/np.sqrt(2)
    return w, v, x


@lru_cache(None)
def frame(slots, kind):
    rng = np.random.default_rng(91)
    eye = np.eye(2*N-1)
    perm, signs, blocks = [], [], []
    for slot in range(slots):
        p = (np.arange(N)+slot)%N if kind == 'cyclic' else rng.permutation(N)
        s = rng.choice([-1,1],N) if kind == 'signed' else np.ones(N)
        ix = p[:,None] - np.arange(N) + N-1
        blocks.append((eye[ix]*s[:,None,None]).reshape(N*N, -1))
        perm.append(p)
        signs.append(s)
    a = np.concatenate(blocks, axis=1)
    u, val, vh = svd(a, full_matrices=False)
    keep = val > 1e-10
    inverse = (vh[keep].T/val[keep])@u[:,keep].T
    return a, inverse, val, np.array(perm), np.array(signs)


def pilot():
    rows = []
    w, _, _ = operands(SEED, 1, 'IQ')
    for kind in ('cyclic', 'permuted', 'signed'):
        for slots in (9, 12, 16):
            a, inv, sigma, _, _ = frame(slots, kind)
            h = inv@w.ravel()
            rows.append(dict(role='algebraic pilot', masks=kind, slots=slots,
                rank=int(sum(sigma>1e-10)), sigma_min=float(sigma[-1]), sigma_max=float(sigma[0]),
                tap_l2=norm(h), supplied_W_error=norm(a@h-w.ravel())/norm(w),
                all_basis_error_2norm=norm(a@inv-np.eye(N*N),2)))
    return rows


def save(rows, finding, **other):
    (HERE/'measurements.json').write_text(json.dumps(dict(settings=SETTINGS,seed=SEED,rows=rows,
        finding=finding,**other), indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    rows = pilot()
    save(rows, 'Nine cyclic output shifts lose rank. Fixed signed receiver permutations span every real 16-square W at nine visits, with better conditioning at twelve.')

DATA_PH_PJ = 6.62607015e-34*299792458/1.540e-6*1e12
PUMP_PH_PJ = DATA_PH_PJ*1540/860
SLOPE, TX, QE, LO, HEAD = .008, .8, .85, 20000., 4.
SETTINGS.update(
    compiler="For each visit l, physical idler k is read at offset k by an IQ hybrid. Hardwire physical idler perm[l,r] with sign[l,r] into logical accumulator r, for BOTH quadratures. Pump offset d=k-j. Compile real taps with the fixed minimum-Euclidean-norm pseudoinverse of A[(r,j),(l,d)]=sign[l,r] if d=perm[l,r]-j. All nominal sums are complex-linear.",
    hardware="One parallel cold SFG guide and 31-tooth signed pump shaper per branch; N coherent 90-degree hybrids, 2N balanced receivers and N static signed I/Q wires per guide. Equal data split, no optical coherent combiner. Sixteen native IQ writers per layer. Branches execute simultaneously for one column per 1 ns; separate stage banks in a pipeline, independent columns in separate frames.",
    optics="Flat-QPM, dispersionless, one rectangular 40 ps time window. Classical Manley-Rowe three-wave ODE sampled in fast time. Fourier matched filters measure 16 central idlers. Ideal frequency sorter/LO mode matching, .8 signal and idler path power transmission, .85 QE. Circular complex detection noise variance (1+received_signal_photons/LO)/QE-effective signal scale, iid across disjoint modes; LO=20000 detected photons per bin. Assumes adequate high-flux receiver linearity. Native writer peak +/-4 per quadrature, ten-bit sine modulator with 6 ps pre-settle, 3 ps pole, both quadratures; next stage receives every time sample including off-grid field.",
    costs="Cold pump, precalculated fixed matrix times fresh W at assumed 20 fJ/real electronic MAC, 1 fJ/input weight, 20 fJ/tap update, .25 wall-to-delivered pump, .2 wall-to-LO before .8 path and QE; 2x190 fJ per IQ receiver per read, 2x20 fJ per signed complex add, 8 pJ common clock, native writer including flat carrier headroom and drives. Fresh reload, compile and pump per column including B>1. External initial bright packet launch shown separately. Excludes memory traffic for compiler ROM, ingress to chip beyond per-weight proxy, static thermal tuning, LO locking, filter fabrication, cooling and compiler overhead beyond dense matvec. Component prices conditional; source slope .008 rad^2/pJ from round 15 at 35 mm. ",
    gate="Each column of BOTH layers <=10% complete-field relative RMS and within 1 dB projected gain. Common calibration fixed before observing X.")

def phasors(freq, samples):
    return np.exp(2j*np.pi*np.outer(freq,(np.arange(samples)+.5)/samples))


def loaded(w, field, slots, angle, rng, steps=12):
    samples = field.shape[1]
    sigbasis = phasors(np.arange(N),samples)
    a, inv, _, p, signs = frame(slots,'signed')
    h = (inv@w.ravel()).reshape(slots,-1)
    peak = np.max(abs(h))
    programmed = np.rint(h/peak*511)*peak/511*angle
    pump = programmed@phasors(np.arange(1-N,N),samples)
    scale = np.sqrt(PUMP_PH_PJ*SLOPE*BRIGHT*TX/slots)
    sig = np.broadcast_to(scale*field[None,:,:],(slots,*field.shape)).copy()
    pu = np.broadcast_to(pump[:,None,:],sig.shape).copy()
    initial = abs(sig)**2
    idl = np.zeros_like(sig)
    def deriv(s,p,i):
        return -p.conj()*i, -s.conj()*i, s*p
    for _ in range(steps):
        states = sig,pu,idl
        increment = deriv(*states)
        total = list(increment)
        for step, weight in ((.5,2),(.5,2),(1.,1)):
            increment = deriv(*(v+step*d/steps for v,d in zip(states,increment)))
            total = [t+weight*d for t,d in zip(total,increment)]
        sig,pu,idl = (v+d/(6*steps) for v,d in zip(states,total))
    coef = (idl@sigbasis.conj().T)/(samples*scale)
    detected = BRIGHT*TX**2*QE/slots
    noise = (rng.normal(size=coef.shape)+1j*rng.normal(size=coef.shape))/np.sqrt(2)
    noisy = coef + noise*np.sqrt((1+abs(coef)**2*detected/LO)/detected)
    reordered = np.take_along_axis(noisy,p[:,None,:],axis=2)*signs[:,None,:]
    out = reordered.sum(axis=0)/angle
    settle = 1-np.exp(-(6+(np.arange(samples)+.5)*T/samples)/3)
    def writer(x):
        setting = np.rint(1022/np.pi*np.arcsin(np.clip(x/HEAD,-1,1)))*np.pi/1022
        return HEAD*np.sin(setting[:,:,None]*settle)
    written = ((writer(out.real)+1j*writer(out.imag))*sigbasis).sum(axis=1)
    work=N*N
    rails=dict(ingress=work,compiler_matvec=20*h.size*work,pump_DAC=20*h.size,
        pump_source=1000*np.sum(programmed**2)/(SLOPE*.25),LO_source=1000*slots*N*LO*(DATA_PH_PJ+PUMP_PH_PJ)/(.2*TX*QE),
        IQ_read=380*slots*N,accumulation=40*(slots-1)*N,clock=8000,
        writer=140*N+1000*N*4*HEAD**2*BRIGHT*DATA_PH_PJ/(.2*.72))
    return written,dict(rails_wall_fJ_column=rails,fresh_fJ_MAC=sum(rails.values())/work,
        optical_cold_pump_pJ=np.sum(programmed**2)/SLOPE, peak_branch_pump_W=np.max(abs(pump)**2)/(T*SLOPE),
        manley_rowe_error=float(np.max(abs(abs(sig)**2+abs(idl)**2-initial))/max(np.max(initial),1e-20)),
        clipped_components=int(np.sum(abs(out.real)>HEAD)+np.sum(abs(out.imag)>HEAD)),
        detected_photons_per_unit_single_branch_weak=detected*angle**2,ideal_tap_norm=norm(h))


def experiment(seed,b,case,slots,angle,samples=M,steps=12):
    w,v,x=operands(seed,b,case)
    basis=phasors(np.arange(N),samples)
    field=x@basis
    stages=[]
    rng=np.random.default_rng([seed,b,57])
    target=x
    for mat in (w,v):
        field,stats=loaded(mat,field,slots,angle,rng,steps)
        target=target@mat.T
        truth=target@basis
        gain=np.sum(field*truth.conj(),axis=1)/norm(truth,axis=1)**2
        recovered=field@basis.conj().T/samples
        stats.update(full_rms=(norm(field-truth,axis=1)/norm(truth,axis=1)).tolist(),
                     projected_gain_dB=(20*np.log10(abs(gain))).tolist(),phase_rad=np.angle(gain).tolist(),
                     full_power_gain_dB=(20*np.log10(norm(field,axis=1)/norm(truth,axis=1))).tolist(),
                     I_RMS=float(np.mean((recovered-target).real**2)**.5),Q_RMS=float(np.mean((recovered-target).imag**2)**.5),
                     first_coordinate_abs_error=abs(recovered[:,0]-target[:,0]).tolist(),
                     nonnative_energy_over_target=norm(field-recovered@basis)**2/norm(truth)**2)
        stages.append(stats)
    price=np.mean([s['fresh_fJ_MAC'] for s in stages])
    return dict(role='conditional loaded cascade',seed=seed,B=b,R=N,K=N,case=case,slots=slots,angle=angle,
        num_samples=samples,RK4_steps=steps,stages=stages,fresh_fJ_MAC=price,useful_MACs_per_layer=b*N*N,
        distinct_incoming_W_per_layer=N*N,charged_incoming_W_per_layer=b*N*N,native_complex_outputs_per_layer=b*N,
        useful_guide_visits_per_layer=b*slots,installed_guides_per_layer=slots,useful_MACs_per_visit=N*N/slots,
        sustained_GMAC_s_per_installed_guide=N*N/slots,installed_IQ_hybrids_per_layer=slots*N,
        balanced_diode_pairs_per_layer=2*slots*N,simultaneous_pump_teeth_per_guide=2*N-1,independent_pump_tap_settings=(2*N-1)*slots,
        compatible_per_source_caps=[64,128,256,516],source_span_THz=(2*N-2)*.025,raw_first_order_idler_bins=3*N-2,
        raw_first_order_idler_span_THz=(3*N-3)*.025,first_order_pair_products=b*slots*N*(2*N-1),
        isolated_cascade_fJ_MAC=price+(140*N+1000*N*4*HEAD**2*BRIGHT*DATA_PH_PJ/(.2*.72))/(2*N*N),
        passed=bool(all(max(s['full_rms'])<=.1 and max(abs(np.array(s['projected_gain_dB'])))<=1 for s in stages)))


if __name__=='__main__':
    prior=json.loads((HERE.parent/'round-0017/measurements.json').read_text())
    rows.extend([r for r in prior['rows'] if r.get('role')=='archived paired comparison'])
    for slots, angle in [(9,.65),(12,.65),(12,1.)]:
        for seed in SEEDS:
            for b,case in ((1,'signed'),(3,'IQ'),(3,'signed'),(3,'null')):
                rows.append(experiment(seed,b,case,slots,angle))
        save(rows,'Signed-permutation frame tested with depleted SFG, cold pump and restored complex native output.')
    print('Complete:',len(rows))
