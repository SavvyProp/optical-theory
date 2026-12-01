"""True optical spectral conjugation reverses Kerr phase while preserving signed QND computation."""
import json
from datetime import datetime,timezone
import numpy as np
from kerr_qnd import execute
from statistical_qnd import fit
from folded_qnd import grid
from reflectors import OUT,dense,relative

def main():
    rows=[]
    for n,pitch in ((16,25.),(32,25.),(64,25.),(96,16.),(128,12.5)):
        rg=np.random.default_rng(4776+n);x=rg.uniform(-np.sqrt(3),np.sqrt(3),(6,n));ws=dense(n,261126);target=x@ws[0].T@ws[1].T
        for bright,rf in ((.15,.35),(.08,.15)):
            pp=[fit(w,(pitch,rf,bright,1.,.8),2,971+n+j)[0] for j,w in enumerate(ws)]
            for echo,noise in [(0,False),(1,False),(2,False),(1,True),(2,True)]:
                z,A=execute(pp[0],x,pitch,bright,rf,1.,'scalar',n//8,4,6,echo,noise,734+n)
                y,B=execute(pp[1],z,pitch,bright,rf,1.,'scalar',n//8,4,6,echo,noise,914+n)
                led=.5*sum(s['scoped_fj_mac']+s['cold_reused_opc_fj_mac'] for s in (A,B))
                rows.append(dict(width=n,kerr_fraction=1.,echo_conjugations_per_mask=echo,quantum_limited_conjugator_noise=bool(noise),
                    internal_power=bright,reference_scaling=rf,fresh_electrical_fj_mac=led,occurring_logical_pump_union=(4*n-1 if echo else 2*n),
                    source_count_note='mirrored program can be derived internally; both high and low grids occur in the active device',two_stage_complex_field_error=relative(y,target),
                    pair_imag_error=np.linalg.norm(y.imag)/np.linalg.norm(target),stages=[A,B]))
            print(n,bright,flush=True)
        save(rows,False)
    save(rows,True)
def save(rows,done):
    d=dict(sequence=62,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='018/041/059/061',
        name='Broadband optical conjugation echo on every signal, programmable and reference field to reverse Kerr while preserving real QND arithmetic',
        construction='Place a broadband degenerate FWM phase conjugator at one half of each programmed mask, or two conjugators at quarter and three-quarter length. In the toggling frame all real-gauge desired Bragg and pair-creation terms retain their sign, while iγ nonlinear Kerr phase changes sign. Mirroring all six actual field envelopes around the native carrier swaps upper/lower pump roles between halves and requires a separable spatial partner for every conjugate output. Two half lengths sum to the original useful interaction. For one echo per mask, the physical arrangement toggles across adjacent masks; all tested Walsh schedules have even length, so the aggregate output returns to its original native frequency and quadrature convention.',
        hypothesis='Exact conjugation of the optical state can remove source- and data-dependent Kerr without knowing x or paying for a programmable time-phase profile. Its unavoidable nonunitary phase-conjugator noise and pump energy, especially when conjugating the bright R/S pulses, may eliminate the nominal gain.',
        falsifier='Propagate full all-frequency complex loaded six-field dynamics with nominal Kerr (γ=κ_B/2), generated reference sidebands, two independent dense W and held-out real native inputs through N128. Compare zero, one and two physical echoes per mask, then inject minimum √2 independent complex vacuum per addressed conjugated mode at each event. Record actual instantaneous total stimulated energy and price the prefilling/refeeding of a shared OPC pump including all prescribed amplitude copies; source-address scope explicitly increases when using mirror bands.',
        assumptions='A unity-amplitude phase-conjugating FWM channel necessarily emits an amplified discarded copy and uses at least twice the summed input photon energy in newly created pairs. Floor ledger uses the larger of its asinh(1) threshold and actual stimulated demand as its incident pulse and charges every actual loss/replacement; an exactly depleted OPC may not sustain target gain. All six fields assumed simultaneously distinguishable after phase conjugation in a common auxiliary mode group. Additional OPC insertion losses/noise beyond quantum limit, pump-phase locking, DC controls, finite OPC depletion dynamics and main amplifier ASE are omitted. No inter-column pump reuse. Raw six-field FWM and unwanted Kerr remain the selective model of 061.',rows=rows)
    tmp=OUT/'proposal-062.tmp';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'proposal-062.json')
if __name__=='__main__':main()
