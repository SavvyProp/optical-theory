"""Cross-check full row accounting, native dimensions and matched fresh/resident optical calibration."""
from datetime import datetime,timezone
import ast,json,math
from weak import HERE
from qualification import read
from portfolio import summary
from quadrature import Front

def run():
    for p in HERE.glob('*.py'):ast.parse(p.read_text(),filename=p.name)
    allrows=read('adaptive-validation');by={x['name']:x for x in allrows};anchors=['real256-60k-or90k-full-seeda','locked-iq256-seedb','locked-iq256-seedc','locked-iq256-fresh-reusable-fit','locked-iq256-resident-reusable-fit','locked-iq256-10ps-edge','locked-iq256-33ps-shutter-source']
    anchors+=['locked-iq256-four-stages','locked-iq256-gain-phase-alpha3','locked-iq256-small8p5pJ-gain-phase-alpha3','locked-iq256-6p6dB-noise','locked-iq256-positive-target-018dB']
    audited=[]
    for name in anchors:
        if name not in by or not by[name].get('stages'):continue
        r=by[name];a=r['area_and_parts'];n=r['real_n']
        assert a['physical_dfg_guides']==18 and a['gain_dies']==2 and n==256
        errs=[abs(v['fj_mac']-1000*(v['pump_pj']+v['soa_pj']+v['ase_pj'])/n**2) for v in r['stages']]
        assert max(errs)<3e-11
        assert abs(r['core_with_1V_gate_fj']-(max(s['fj_mac'] for s in r['stages'])+1000*a['gate_pj_1V']/n**2))<3e-11
        assert abs(a['TOPS']-2*n*n*a['rate_Gvec_s']/1000)<3e-9
        for v in r['stages']:
            if 'full_3T_aperture_rms' in v:
                assert abs(v['full_3T_aperture_rms']**2-(v['full_rms']**2+v['emitted_power_outside_T_over_target']))<1e-12
        audited.append(name)
    matched={}
    first=by.get('locked-iq256-fresh-reusable-fit');second=by.get('locked-iq256-resident-reusable-fit')
    if first and second and 'stages' in first and 'stages' in second:
        assert first['seed']==second['seed'] and first['calls']==second['calls']==96 and Front(**first['front'])==Front(**second['front'])
        assert first['config']['reads']==1 and second['config']['reads']==96
        diffs=[[abs(a[0][key]-b[0][key]) for key in ('full_rms','min_local_db')] for a,b in zip(first['residence_windows'],second['residence_windows'])]
        assert max(x for z in diffs for x in z)<1.e-8
        matched=dict(seed=first['seed'],fresh_independent_matrices_per_stage=first['calls'],resident_independent_vectors_per_stage=second['calls'],
                     per_stage_first_field_and_gain_statistic_abs_discrepancy=diffs)
    z=dict(updated_UTC=datetime.now(timezone.utc).isoformat(),verified_physical_and_energy_records=audited,matched_comparison=matched,
           Python_parse='all analysis modules',scope='Exact recomposition of protected energy and 3T RMS, TOPS/real-MAC convention, guide counts, same-device fresh/resident first optical output and gain.')
    p=HERE/'validation.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(z,indent=1)+'\n');tmp.replace(p)
    return z
if __name__=='__main__':print(run())
