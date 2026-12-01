"""Exact strong-coupled, detuned guide test of the parity rotation compiler."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.linalg import eigh,expm
from neighbor_cell import OUT,dense,compile,relative

def target_taps(case,h):
    n=h.size//2+1;T=np.eye(n)
    if case=='even':
        return np.diag(np.cos(h[::2])),0
    selected=np.flatnonzero(abs(h[1::2])>1e-14)
    m=1 if not len(selected) or selected[0]%2==0 else -1
    for i in selected:
        th=h[2*i+1]*(-1)**i;c,s=np.cos(th),np.sin(th)
        T[i:i+2,i:i+2]=[[c,-s],[s,c]]
    return T,m

def propagate_layer(case,h,B,pad,frame,correct):
    n=h.size//2+1;original,m=target_taps(case,h)
    hv=h.astype(complex)
    if correct and case=='odd':
        for l in np.flatnonzero(h[1::2]):
            di,ai=(l,l+1) if l%2==0 else (l+1,l)
            hv[2*l+1]*=np.exp(1j*(frame[ai]-frame[di]))
    loc=np.arange(-pad,n+pad)
    sums=loc[:,None]+loc;H=np.where((sums>=0)&(sums<2*n-1),hv[sums.clip(0,2*n-2)],0.)
    # Rotate q_j and a_i by their discrete phase-mismatch detunings, producing a
    # constant Hermitian generator. All frames close after an integer B cycles.
    G=np.block([[np.diag(2*np.pi*B*loc),-1j*H.conj().T],
                [1j*H,np.diag(2*np.pi*B*(loc-m))]])
    e,V=eigh(G,check_finite=False)
    # Project onto the logical parity rails (odd <-> odd pump layers preserve it).
    ids=np.array([pad+i+(len(loc) if i%2 else 0) for i in range(n)])
    W=(V[ids]*np.exp(-1j*e))@V[ids].conj().T
    new=frame.copy()
    if correct:
        before=W*np.exp(1j*frame)[None,:]
        want=np.exp(1j*frame)[:,None]*original
        phase=np.sum(before*want.conj(),axis=1)
        new+=np.angle(phase+1e-30)
    return W,new

def operator(p,s,B,pad,correct):
    n=p[0][1].size//2+1;acc=np.eye(n,dtype=complex);frame=np.zeros(n);largest=0.
    for case,h in p:
        U,new=propagate_layer(case,h,B,pad,frame,correct)
        largest=max(largest,float(np.max(abs(new-frame))))
        acc=U@acc;frame=new
    return s*np.exp(-1j*frame)[:,None]*acc,largest

def direct_check():
    # Solve one guide directly in the physical z-dependent frame at high
    # resolution as an independent verification of the detuning transformation.
    w=dense(4,814)[0];p,s=compile(w);case,h=p[2];T,m=target_taps(case,h)
    n=4;loc=np.arange(n);ix=loc[:,None]+loc;H=h[ix]
    prop=np.eye(2*n,dtype=complex);B=2;steps=4096;z=np.zeros((n,n))
    for j in range(steps):
        hz=H*np.exp(2j*np.pi*B*(loc[:,None]-loc-m)*(j+.5)/steps)
        prop=expm(np.block([[z,-hz.conj().T],[hz,z]])/steps)@prop
    ids=np.array([i+(n if i%2 else 0) for i in loc])
    Q,_=propagate_layer(case,h,B,0,np.zeros(n),False)
    np.testing.assert_allclose(Q,prop[np.ix_(ids,ids)],atol=4e-6)

def run():
    direct_check();rows=[]
    for n in (8,16,32,48):
        mats=dense(n,261126);compiled=[compile(w) for w in mats]
        E=1000*sum(np.sum(h*h) for _,h in compiled[0][0])/(.032*.25*n*n)
        for B in (1,2,4,8,16,32):
            for trim in (False,True):
                tests={}
                for pad in (0,3):
                    (A,aa),(C,bb)=[operator(p,s,B,pad,trim) for p,s in compiled]
                    tests[f'guard_{pad}']=dict(single=relative(A,mats[0]),pair=relative(C@A,mats[1]@mats[0]),largest_virtual_layer_phase=max(aa,bb))
                rows.append(dict(width=n,phase_slip_periods=B,virtual_phase_tracking=trim,source_pump_teeth=2*n-1,
                         three_core_guides_plus_boundary=4,native_cw_guide_visits=4*n-3,
                         pump_relative_group_delay_ps_at_25ghz=40*B,extreme_rail_walkoff_ps_at_25ghz=80*B,
                         finite_packet_repeated_symbol_lower_bound=2*B+1,
                         fresh_flat_pump_fj_mac=E,flat_symbol_with_walkoff_guard_pump_fj_mac=E*(2*B+1),
                         tests=tests))
        print(n,flush=True)
    d=dict(sequence=31,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='030',
        name="One detuning-selected SFG guide per neighbor parity, with exact nonlinear propagation and virtual phase correction",
        construction="Each parallel QR layer has adjacent edges of only one parity. In the populated data-even/idler-odd register it needs only difference m=+1 or m=−1, not both. Use separate optimally quasi-phase-matched static sections for +1,−1 and for singular modes m=0; no synthesis-by-averaging penalty for the one selected grating harmonic. For each layer set H_ij(z)=h[i+j] exp(2πiB(i−j−m)z). Transform to a rotating frequency-bin frame to propagate the resulting constant 2N-mode Hermitian generator exactly at strong rotation. Test virtual frequency-phase frames: program the known discrepancy in an ideal next edge as a pump phase difference and trim the remaining per-tooth phase at extraction.",
        hypothesis="A longitudinal difference-index phase match could physically realize the otherwise abstract mask of the exact universal Givens/Hankel compiler. Nonresonant couplings induce coherent phase errors; calibration might cancel their diagonal component with existing complex pump phases.",
        falsifier="Compare the rotating-frame propagator to 4096 direct physical-z slices. Test two fresh dense matrices up to width 48, for up to 32 integer phase slips, with and without fitted local virtual frames and adjacent parasitic bins. Count pulse walkoff as an independent limit.",
        assumptions="CW flat-guide dynamics with pump group delay midway between the two color rails and linear dispersion. B cycles of phase slip per neighboring difference require B/Δf pump-to-rail group-delay mismatch and 2B/Δf extreme rail walkoff. A finite packet must hold the same comb symbols for at least 2B extra periods to reach one central complete-overlap period in the uncompensated one-section mapping; the train estimate counts the extra pump energy at fixed 40ps brightness and original guide slope. Multiple quasi-phase sections for sign, singular and boundary increase fabricated guides; high-Q alternative, inter-pass gain/noise, pump depletion, higher-order dispersion and practical group-delay lengths are still unqualified. Virtual phase update assumes full calibrated active computational block and only terminal per-tooth trim. Partial pump only here, strong propagator end-to-end includes coherent out-of-band loading.",rows=rows)
    (OUT/'proposal-031.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':run()
