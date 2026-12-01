"""Write the compact research audit from actual proposal and worker artifacts."""
import json
from pathlib import Path
from datetime import datetime,timezone
O=Path(__file__).resolve().parent
def doc(n):return json.loads((O/f'proposal-{n:03}.json').read_text())
def link(n,label=None):return f'[{label or str(n)}](proposal-{n:03}.json)'
def rowmatch(n,p):return next(r for r in doc(n)['rows'] if p(r))
def pct(x):return f'{100*x:.1f}%'
def main():
    props=sorted(O.glob('proposal-*.json'));ids=[json.loads(x.read_text())['sequence'] for x in props];statuses={k:json.loads((O/(k+'-status.json')).read_text()) for k in ('inverse','packed')}
    hd=doc(74);w=doc(72);rows=doc(66)['rows'];seeds=doc(71)['rows']
    r64=rowmatch(66,lambda r:r['width']==64 and r['columns']==8 and r['reuse']=='power' and not r['untracked_rail_drift'])
    r128=rowmatch(66,lambda r:r['width']==128 and r['columns']==8 and r['reuse']=='power' and not r['untracked_rail_drift'])
    tested=[z for z in hd['rows'] if z['matrix_kind'] in ('dense','rank_dependent','orthogonal') and z['width']==64]
    e=[r['source_fresh_pumps_and_queue_fj_mac'] for r in tested];er=[r['noiseless_input_tasks']['eight_uniform']['relative_plus_gain'] for r in tested]
    hot=[r['noiseless_input_tasks']['one_hot']['relative_plus_gain'] for r in tested];over=[r['noiseless_input_tasks']['native_headroom_aligned']['exact_first_stage_peak'] for r in tested]
    wr=[r for r in w['rows'] if r['width']==64 and r['columns_per_reused_pump']==8][0]
    held='Four' if len(tested)==4 else str(len(tested))
    text=f"""# Full-width Hankel investigation

Updated {datetime.now(timezone.utc).isoformat(timespec='seconds')}. This stream recorded {len(ids)} architecture constructions, physical revisions and falsifiers. The last in-flight N128 coherent-return sweep finished 11 seconds after the scheduled cutoff. The inverse designer logged {statuses['inverse']['count']:,} fit trials and the finite-pump packed-column search logged {statuses['packed']['trials']:,}. [Inverse trials](inverse-trials.jsonl) · [Packed trials](packed-trials.jsonl)

**The most promising tested family is a multipass, folded FWM accumulator for signed-real optical inputs.** {held} independently programmed dense, orthogonal and rank-deficient 64×64 matrix pairs with groups of 12 independent inputs cost **{min(e):.2f}–{max(e):.2f} fJ per useful real MAC** in the modeled optical components. Their eight ordinary held-out unit-scale vectors gave **{pct(min(er))}–{pct(max(er))} two-stage field RMS** including an unloaded gain-noise estimate. These costs include first fills, a coherently injected fraction of the original weight waveform on subsequent columns, fixed-reference returns, three stored signal rails, inter-mask storage loss and active gain. A seven-trial propagation with vacuum noise inside the six-field nonlinear dynamics gave {wr['mean_fj_mac']:.2f} fJ/MAC and {pct(wr['monte_carlo_total_rms'])} RMS at N64 with eight columns. Material sign control, modal isolation, source/driver bias and high-rate routing remain open. {link(71)} · {link(72)} · {link(74)}

One held-out N96 orthogonal matrix pair reached **9.25 fJ/MAC and 9.8%** on the pooled unit-scale vectors. Two additional general dense N96 matrix pairs each cost 9.54 fJ/MAC and reached 10.4% and 11.0% under exactly the same fixed operating rule. This distinction matters when using the architecture to implement a newly supplied full matrix. {link(74)}

## How the full matrix is written

Split a signed native comb x into two spatial rails and reverse the frequency order of one copy. In each pass one shaped pump comb couples both rails to an accumulating native comb. One fixed optical reference drives Bragg scattering, the other drives pair creation. The reversal makes **both** interactions index the same pump tooth i+j. In the matched mean-field equations, the sum of one input rail and the complex conjugate of the other is conserved. The accumulator therefore receives a full Hankel partial product on every pass. Walsh sign masks give an explicit compiler from any real W by expanding each anti-diagonal over its contributing input columns. M is the next power of two at or above N. The external accumulator returns N signed native frequencies; no receiver/comb writer enters this path. A fresh W always provides fresh programmed masks. Total source addresses are 2N, including the one fixed reference outside the program band. The fixed reference coinciding with the central program tooth still needs its own optical spatial mode and amplitude. {link(59)} · {link(65)}

The compiler credits N² useful real MACs per column. Each Hankel pass generates many physical multiplications constrained by the chosen anti-diagonals. Over a complete arbitrary W, useful independent MACs per guide traversal are N²/M. The group schedule lets a single real shaped pulse physically work on K distinct columns before changing the mask. The associated three-rail queue waits (K−1) safe slots between masks. At 320 ps and N64, at least **21 replicated compute lanes** are required for 1 Gvector/s, each with three sign-managed nonlinear sections in the assumed design. At K12 the wait between masks is 3.52 ns, corresponding to about 0.70 m of fiber delay per waiting path. A low-rate one-guide diagram alone does not establish the installed-part advantage at that throughput. {link(66)} · {link(75)}

## Comparisons at matched optical ports

| Width and workload | Energy per useful real MAC | Two-stage result | Physical scope |
|---|---:|---:|---|
"""
    for n,K,kind in [(64,1,'fresh'),(64,4,'fresh'),(64,8,'power'),(96,8,'power'),(128,8,'power')]:
        rr=next(r for r in rows if r['width']==n and r['columns']==K and r['reuse']==kind and not r['untracked_rail_drift'])
        text+=f"| N{n}, K{K}, {kind} | {rr['fresh_amortized_fj_mac']:.2f} fJ | {pct(rr['pair_total_proxy'])} | Measured loaded waveform with small-signal gain covariance, probe set in {link(66)} |\n"
    text+=f"""
The N128 eight-column result crosses the energy target and misses the approximate 10% precision workpoint. In the N64 independent-matrix challenges, legal one-hot inputs had {pct(min(hot))}–{pct(max(hot))} relative noise-plus-field error because their reference RMS was smaller. Aligning a legal input with the signs of a row raised a true first-stage coordinate to {min(over):.1f}–{max(over):.1f} times the native unit. Relative errors on near-zero outputs and values exceeding native headroom are reported separately. {link(66)} · {link(74)}

## What rejected simpler variants

- Retaining both colors of a repeated programmable SFG Hankel product gives broad mathematical reach for arbitrary W. When the data and idler drive the finite pump, spectral-shape changes can dominate a small net energy depletion. Constructive native Householder dilation supplies a separate exact baseline. An adjoint companion can cancel the SFG pump derivative under matched couplings, and two independent real columns can supply useful work on both of its rails. {link(5)} · {link(12)} · {link(20)} · {link(27)} · {link(33)}
- The single native FWM guide requires both P+q_B=R+b and P+S=q_S+b. These imply **R+S=q_B+q_S** in frequency, propagation constant and any additive orbital label. A third interaction between the bright references and data rails can therefore appear. The passive modal labels alone cannot phase-mismatch it. Alternating the material’s nonlinear sign and flipping only P can average this and Kerr phase away, but needs two specific desired nonlinear tensor elements to retain matched magnitude. Separating the Bragg and pair-creation guides removes the compulsory overlap physically and adds traversals, noncommutation, optical routing and noise. {link(61)} · {link(64)} · {link(67)} · {link(69)}
- The full-width frequency masks can instead use one cumulative relative group delay. In ideal arithmetic this provides a full Fourier compiler at exactly N visits for every width. In a one-period N64 packet the complete output waveform fails without guard light. The projected two-stage error was 66% for the full Fourier scheme with centered delay and no guard. A half-period cyclic guard on each end restored the modeled full waveform. The signed half-slot scheme required a quarter-period guard at each end and a separately powered finite phase-conjugating projector. {link(68)} · {link(70)}
- Within-guide group-delay mismatch still mattered after ideal end-of-guide phase correction. At N96 a 0.05 ps maximum pair delay changed the full computed field by 3.4%, and 0.2 ps changed it by 13.8%. This constrains gains from simply extending the guide. {link(76)}
- Increasing matrix width cannot replace explicit noise propagation. A separate chain of 16 independently supplied orthogonal matrices preserves true norm and tests native gain at each stage. At N32 the ordinary-gain Householder system reached 16.7% complex RMS at stage 16. Its ideal twin phase-sensitive gain reduced this to 14.0%. Positive restored gain permits another connection; finite precision still deteriorates. {link(47)}

## Reproduce and interpret the records

All numbered proposals include construction, falsifier, source counts, energy scope and sampled data. The adjacent Python experiment modules regenerate them in the repository’s numerical environment. {link(71,'Coherent-return equations and populated-pulse data')} · {link(72,'Stochastic measurements')} · {link(74,'Independent matrix/data challenge')} · {link(75,'Throughput, control and part counts')}

The fresh group energies remain electrical estimates under the archive’s optical conversion and gain assumptions. Seven stochastic draws measure a first-order uncertainty. Exact quantum nonlinear evolution, simultaneous counter-sign nonlinear media, thermal drift and a measured component/bias ledger have not been established. The 10 fJ target is a comparison reference across all reported cases.
"""
    (O/'findings.md').write_text(text)
if __name__=='__main__':main()
