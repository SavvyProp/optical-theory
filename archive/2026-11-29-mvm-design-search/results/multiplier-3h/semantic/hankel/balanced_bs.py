"""Co-design Bragg scattering and degenerate conjugate preparation on one pump grid."""
import json
from datetime import datetime,timezone
from functools import lru_cache
import numpy as np
from coherent_bands import OUT,dense,fit
from subvisits import HNU_DATA

C=299792458.;F_DATA=C/1.54e-6
SLOPE_REF=.468
EFF_P=.25; EFF_R=.4; RET=.99*10**(-.8/10)

def grid(n,ghz=25.,guard=1):
    d=ghz*1e9;w=(n-1)*d
    # Centers lie on a common half-FSR grid when N is even.
    offset=(1.5*(n-1)+guard)*d
    return dict(spacing_ghz=ghz,native_center_thz=F_DATA/1e12,program_center_thz=(F_DATA+offset)/1e12,
              program_teeth=2*n-1,reference_frequency_thz=(F_DATA-offset)/1e12,idler_center_thz=(F_DATA+2*offset)/1e12,
              source_union_addresses=2*n,source_union_span_thz=(2*offset+w)/1e12,guard_spacings=guard,
              admits_6p5thz=(2*offset+w)/1e12<=6.5)

def coupling(ghz,calib):
    # Original 50-mW CW telecom pump, 20-ps reference duration = 1 pJ.
    ref_pj=(1e3/ghz)*.05
    return np.arcsin(np.sqrt(SLOPE_REF))*calib/ref_pj,np.arcsinh(np.sqrt(SLOPE_REF))*calib/ref_pj

def ledger(h,s,k,f,ghz,calib,refpath,cohort=1):
    n=h.shape[1]//2+1; bs,pc=coupling(ghz,calib);L=int(sum(k));depth=len(k);q=.99*10**(-.8/10)
    # Each layer always has a cold weight packet on the first changing-W call.
    # Across repeated adjacent columns a synchronized per-mask store credits
    # both packets' residual mode, with an extra gap-credit only once per layer.
    cold_fraction=1-(cohort-1)/cohort*q
    B=np.sum(np.sum(abs(h)**2,axis=1)/k**2 * (cold_fraction+(k-1)*(1-q)))/(bs**2*EFF_P)
    if refpath=='paired_resets':A=(depth*cold_fraction+(L-depth)*(1-q))/EFF_R
    else:A=(cold_fraction+(L-1)*(1-q))/EFF_R
    ref_e=np.sqrt(B/A)
    pp=np.sum(abs(h)**2,axis=1)/(k*bs)**2/ref_e
    charge_program=B/ref_e
    charge_ref=ref_e*A
    v=grid(n,ghz)
    hnu_i=HNU_DATA*v['idler_center_thz']/v['native_center_thz']
    # Matched conjugate pair holds equal total occupied data and idler photons
    # at every ideal rotation, irrespective of the programmed matrix.
    gain_inline=f*60000*(HNU_DATA+hnu_i)*(1-10**(-.5/10))*L/(n*.121)
    G=s*s/f; terminal=60000*HNU_DATA*(1-1/G)/(n*.121)
    # Degenerate FWM phase conjugator with unseeded idler produces sinh(r)x*.
    # Attenuate its surviving sqrt(1+f)x to sqrt(f)x for the computational rail.
    prep_opt=np.arcsinh(np.sqrt(f))/pc
    # 2 pump photons per generated photon pair; include depletion replacement
    # in addition to the physically available original temporal mode.
    pair_pj=2*n*f*60000*6.62607015e-34*v['program_center_thz']*1e12*1e12
    prep_fresh=1000*max(prep_opt,pair_pj)/(EFF_R*n*n)
    prep_return=1000*(max(prep_opt,pair_pj)*(1-q)+q*pair_pj)/(EFF_R*n*n)
    var=(G*(L*(10**(.5/10)-1)+1)-1)/60000
    return dict(full_width=n,main_visits=L,total_visits=L+1,reference_pulse_pj=ref_e,program_pulse_pj=pp.tolist(),
               chosen_average_pump_pj=float(np.mean(pp)),largest_program_pj=float(np.max(pp)),
               program_fj_mac=1000*charge_program/n**2,reference_fj_mac=1000*charge_ref/n**2,inline_fj_mac=gain_inline,terminal_fj_mac=terminal,
               prep_pulse_pj=prep_opt,prep_manley_rowe_pj=pair_pj,prep_cold_fj_mac=prep_fresh,prep_steady_fj_mac=prep_return,
               cold_prep_partial=1000*(charge_program+charge_ref)/n**2+gain_inline+terminal+prep_fresh,
               steady_fixed_prep_partial=1000*(charge_program+charge_ref)/n**2+gain_inline+terminal+prep_return,
               complex_variance=var,reference_policy=refpath,same_program_columns=cohort)

def main():
    rows=[]
    for n in (8,16,24,32,48):
        mats=dense(n,261126)
        for depth in (n//2+1,n):
            h,s,_=fit(mats[0],depth,19017+n*97,training='unitary',maxiter=450)
            for ghz in (12.5,25.,50.):
                for c in (.5,1.):
                    for rho in (1,2,4,8,16):
                        k=np.full(depth,rho,dtype=int)
                        for reset in ('one_reference','paired_resets'):
                            fresh=ledger(h,s,k,.5,ghz,c,reset)
                            warm=ledger(h,s,k,.5,ghz,c,reset,17)
                            rows.append(dict(width=n,depth=depth,scale=s,microvisits=rho,grid=grid(n,ghz),relative_coupling=c,fresh=fresh,fixed_W17_adjacent=warm))
        print(n,flush=True)
    out=dict(sequence=24,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='021/017',
        name="Reference-assisted Bragg-scattering Hankel cell and same-grid degenerate FWM conjugating preparer",
        construction="Place native data at S, a reference at R=S−D, a 2N−1-tooth program at P=S+D, and the reversed-order idler at A=S+2D. Bragg scattering A=S+P−R realizes a number-conserving Hankel mode map. Degenerate FWM from the SINGLE CENTRAL P tone creates the exact conjugating companion A=2P−S on the same physical tooth order. A quantum-limited parametric preparer emits sqrt(1+f)x and sqrt(f)x* before attenuating the former to sqrt(f)x. Two independent reciprocal pairs share the program AND reference in the main guide. Each program depletion term vanishes by transpose pairing; the reference backaction is a linear combination of the conjugate same terms and also zero in a pure resonant-FWM Hamiltonian.",
        hypothesis="Operating all modes near the telecom band eliminates the large-detuning extra source needed by the SFG conjugator. A single source comb supports both the computational and reference/preparation frequencies. Both main pumps may be replenished locally only after charging the independent incident pulse plus explicit route loss.",
        falsifier="Check that native, reference, program and idler frequency supports have at least one tooth of separation. Price the optimized reference/weight energy split at each loaded finite-width control, from fresh reference per matrix at one extreme and per-mask reference at the other. A following data-dependent Kerr phase and filtering test must verify whether the correlated two-pump state actually survives through all microvisits.",
        assumptions="Coefficient scenario only: use 0.468 reported single-pump conversion at 50 mW CW as an anchor (archive scattering_multipliers, original primary https://doi.org/10.1021/acsphotonics.4c02447). The same coefficient for nondegenerate two-pump Bragg scattering, phase conjugation, dual reciprocal polarization, and the full finite comb load is an unmeasured extrapolation; half-strength cases included. Pulse length=1/FSR, both pump spectra limited at source to 2N distinct addresses. Optimize product field angle proportional to sqrt(E_P E_R). 25% wall programmed pump and 40% wall fixed pumps, 0.8dB+1% usable-power loss between reuses, both-color inline 0.5dB and 12.1% wall, restored terminal scale. Near-degenerate phase matching, XPM/SPM, broadening/detuning, raw parasitic modes, filter/parts and adjoint-pair noise unverified. New unrelated matrices keep every new mask cold, fixed prep may be reused across any W. Full energies are partial; fresh and 17-adjacent-column schedules separate. Long external delay recovers fresh charges.",
        grid_limits=[grid(n,d) for n in (32,48,64,96,128,160,256) for d in (12.5,25.,50.)],rows=rows)
    (OUT/'proposal-024.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
