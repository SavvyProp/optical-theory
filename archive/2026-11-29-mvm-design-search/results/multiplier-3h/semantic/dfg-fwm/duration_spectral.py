"""Evaluate packet compression as a physical route to previously only assumed
chi(2)/chi(3) action energies, enforcing every occupied native frequency bin.
"""
from math import pi,log,sqrt,asinh
import json
from bs_modes import ROOT,record
from stationary_ref import MEASURED_MATERIAL_EPI2

JANKOWSKI_DB_SQRTPJ=35.5
FWHM_FS=80.
SECH_EFF_FS=2*FWHM_FS/1.762747174
E_DFG_80=(20/log(10)*asinh(1.)/JANKOWSKI_DB_SQRTPJ)**2
E_DFG_40=E_DFG_80*40000/SECH_EFF_FS


def selected():
    rr=json.loads((ROOT/'008.json').read_text())['tested']
    pick={}
    for r in rr:
        a=r['first']
        if a['cgain']==3. and a['skirt']==.4 and a['unit_conjugator_total_optical_pj']==.3:
            pick[(a['n'],a['m'],a['b'])]=r
    return pick


def geo(n,m,b,C):
    width=max(n,m);pitch=.025*C
    return dict(C=C,effective_duration_ps=40/C,spacing_ghz=25*C,second_stage_largest_n=width,
        active_pump_thz=(width*b-1)*pitch,data_thz=(width-1)*pitch,
        full_raw_mix_thz=(width*(b+1)-2)*pitch,
        fits_6p5_pump=(width*b-1)*pitch<=6.5+1e-8,
        fits_6p5_all=(width*(b+1)-2)*pitch<=6.5+1e-8)


def case(n,m,b,r,C):
    spec=geo(n,m,b,C);a=r['first'];d=r['second']
    unit=E_DFG_40/C;ratio=unit/.3
    # Repricing at fixed programmed r values changes the absolute capacity,
    # not the small-signal two-stage arithmetic or quantum spontaneous noise.
    return dict(**spec,n=n,m=m,b=b,transfer='DFG double conjugation 008',inferred_uniform_unit_pj=unit,
        extrapolated_dfg_fresh_pump_only_fj_mac=a['partial_fresh_fj_mac']*ratio,
        inferred_mean_mono_mw_per_active_slot=1000*a['final_mono_optical_pj']*ratio/(40/C),
        worst_legal_fraction_scaled=max(a['max_required_pump_fraction_on_legal_inputs'],d['max_required_pump_fraction_on_legal_inputs'])/ratio,
        minimum_measuredchi2_improvement_to_hit_hypothetical_0p3pj=unit/.3,
        total_epi2_BSFWM_Lei_guide_extrapolation_pj=MEASURED_MATERIAL_EPI2/C,
        hypothetical_bs_total_power_mw_for_pi2=(MEASURED_MATERIAL_EPI2/C)/(40/C)*1000,
        temporal_imagers_at_least=2,loss_and_energy_imagers_unpriced=True)


def nway_spacing(length,pitch,df,n):
    # Oliver et al., supplement S86 & S89; SI angular frequencies.
    dw=pitch*1e9*2*pi;om=df*1e12*2*pi
    b3=2*pi/(length*dw**2*om)
    b4=4*b3/(n*n*om)
    return dict(length_m=length,pitch_ghz=pitch,pump_to_ZGVD_detune_thz=df,target_modes=n,
                minimum_abs_beta3_ps3_per_m=b3*1.e36,compatible_max_beta4_ps4_per_m_at_that_beta3=b4*1.e48)


def round22():
    rs=[]
    for (n,m,b),r in selected().items():
        cap_all=6.5/((max(n,m)*(b+1)-2)*.025)
        cap_p=6.5/((max(n,m)*b-1)*.025)
        for C in sorted(set([1.,2.,4.,8.,max(1.,cap_all),max(1.,cap_p),40000/SECH_EFF_FS])):
            rs.append(case(n,m,b,r,C))
    record(22,parent=8,name='Dispersion-engineered short-pulse DFG with native-grid compression and spectral expansion',
        hypothesis='Precompress an entire native optical packet before the nonlinear stage and stretch it back after mixing to access stronger short-pulse parametric action without changing the external input or output format. Evaluate against a primary-source gain coefficient and explicit active/raw bandwidth.',
        construction='An ideal achromatic input temporal imager maps t→t/C, increasing every independent comb spacing and the total optical spectrum by C. The weight source must be preformatted to the same compressed internal grid or receive its own imager. An inverse output imager restores 25 GHz, followed by the native reindexer required by 008. Count at least these two extra phase-coherent imaging systems and any independent pump-band imager separately. The estimate gives them unity efficiency to bound optical improvement.',
        calibration_chi2={'primary':'https://arxiv.org/abs/2104.07928','measured':'Jankowski et al. characterized optical parametric generation in a 6 mm TFLN guide with 80 fs pulses at 1045 nm, fitting 35.5 dB/sqrt(pJ), 71 dB at 4 pJ, 2.2% measured pump input coupling. They did not operate a 40 ps, 25 GHz-grid, bright arbitrary matrix DFG converter.',
            'derivation':'Treat fitted peak small-signal power exponent as 20 r/log(10) dB for the modal squeezing parameter r, set r=asinh(1), and compare energy at equal peak intensity. For intensity sech², effective energy/peak duration is 2 FWHM/1.76275. The extrapolation transfers degenerate OPG pulse behavior to a different nondegenerate DFG target; this is a device-scale comparison, not a verified lower/upper bound.',
            'peak_unit_pj_at_reported_pulse':E_DFG_80,'effective_sech_duration_fs':SECH_EFF_FS,'uniform_40ps_unit_pj_inferred':E_DFG_40},
        calibration_chi3={'primary':'https://doi.org/10.1021/acsphotonics.4c02447','archived_uniform40ps_epi2_pj':MEASURED_MATERIAL_EPI2,'scope':'2.12 cm AlGaAs CW degenerate FWM parameter extrapolation to equal two-pump BS.'},
        independent_demonstrations=['https://doi.org/10.1364/OL.563017 (Ko et al.: a single PPLN MVM measured at 3 and 5 GHz, rows serialized in time; native spectrum-to-spectrum regeneration is outside that demonstration).','https://doi.org/10.1103/PRXQuantum.4.020306 (Serino et al.: multi-output single-photon temporal-mode decoder).','https://doi.org/10.1103/PhysRevResearch.7.023108 (Oliver et al.: three-way BS-FWM; supplemental S86 and S89 constrain selective mode counts and spacing).'],
        falsifier='Reject C if the active or explicitly required raw generated band exceeds 6.5 THz, if peak power is unavailable, or if depleted control photon capacity is insufficient. Uniform compression reduces energy per pulse by 1/C in both power-driven idealized interactions while leaving required peak power unchanged; holding the signal photons increases fractional loading by C. Pulsed peak nonlinear gain or total pulse energy by itself cannot establish the shared-mode matrix transfer.',
        tested=rs,selective_nway_leading_order_dispersion_requirements=[nway_spacing(L,p,20.,n) for L in (.0212,1.,100.,1000.) for p in (25.,100.,400.) for n in (16,64,128)])
if __name__=='__main__':round22()
