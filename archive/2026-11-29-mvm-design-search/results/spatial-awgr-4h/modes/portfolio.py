"""Rebuild performance, static-power headroom and native-capacity comparisons."""
from datetime import datetime,timezone
import csv,json,math,sys
from pathlib import Path
from weak import HERE,HPJ,layout
sys.path.insert(0,str(HERE))
from audit import floorplan,optical_calendar
from electrical import budget

HOLD=['fixed-96','bus-independent-96','decision-a-96','adaptive-validation']
PILOT=['area-capacity-focus','precision-guided','low-brightness-grid','quadrature-guided','quadrature-retuned',
       '50mm-width-retuned','quadrature-regimes','asymmetric-quadrature','material-duplex-loaded','material-dual-bank-loaded']

def records(stems):
    for stem in stems:
        path=HERE/(stem+'.jsonl')
        if not path.exists():continue
        for line in path.open():
            if not line.endswith('\n'):continue
            r=json.loads(line)
            if len(r.get('stages',[]))!=2 or r.get('kind','dense')!='dense':continue
            yield stem,r

def power_floor(r):
    c=r['config'];m=c['modes'];n=m*c['teeth'];a=layout(c)
    if c.get('soa_group',1)!=1 or c.get('mid_gain_db',0.)>0:return None
    G=min(c.get('cap_db',30.),c['gain_db']+c['trim_db'])*math.log(10.)/10
    issue=1/r.get('rate_gvec_s',r.get('rate',a['rate_gvec_s']))
    rho=.35**(issue/1.2);shaft=[]
    for stage in r['stages']:
        extracted=stage['soa_pj']*.121
        # Each SOA stores Esat*ln(G) above transparency as specified by the
        # fitted saturation law. Drain after the shot leaves a residual that
        # decays until the next ideal instantaneous preparation.
        incremental=max(0.,m*c['sat_pj']*G-extracted)*(1-rho)
        shaft.append(incremental*1000/(n*n))
    return max(shaft)

def carrier_budget(c,r,n,gate_pj):
    if c.get('soa_group',1)!=1 or c.get('mid_gain_db',0.):return {}
    L=layout(c);rate=r.get('rate_gvec_s',r.get('rate',L['rate_gvec_s']));rho=.35**(1/rate/1.2);gain=math.log(10)/10*min(c.get('cap_db',30.),c['gain_db']+c['trim_db'])
    U=c['modes']*c['sat_pj']*gain;gt=1e3/n**2
    full=[];hyb=[];fixed=[]
    for s in r['stages']:
        extracted=.121*(s['soa_pj']+s['ase_pj'])
        decay=max(0.,U-extracted)*(1-rho)
        ideal=decay+extracted
        full.append((s['pump_pj']+gate_pj+ideal)*gt)
        hyb.append((s['pj_vector']+gate_pj+decay)*gt)
        fixed.append((.01*n*n-s['pump_pj']-gate_pj)*rate)
    return dict(full_ideal_carrier_plus_pump_gate_fj=max(full),hybrid_12pct_work_ideal_storage_fj=max(hyb),
                maximum_full_terminal_rail_mW_at_10=min(fixed))

def summary(stem,r):
    c=r['config'];m,k,p=c['modes'],c['teeth'],c['parallel'];n=m*k;s,t=r['stages']
    try:
        f=floorplan(c);u=floorplan(c,False);cl=optical_calendar(c);a=layout(c)
    except ValueError:return None
    rate=r.get('rate_gvec_s',r.get('rate',a['rate_gvec_s']));tops=2*n*n*rate/1000.
    loads=budget(r);e=loads['terminated_50_ohm'][2];e22=loads['terminated_50_ohm'][3]
    direct=bool(c.get('fresh_matrices',False));calls=r.get('calls',6);streams=r.get('streams',1)
    fit=c.get('model_fit','none');probes=(n if fit in ('full','hybrid') else c.get('fit_samples',12))*c.get('fit_rounds',1) if fit!='none' else 0
    source=r.get('name',r.get('id',f'{stem}:{m}x{k}:{p}:{c["gain_db"]:.3f}'))
    quality=max(s['full_rms']/.10,t['full_rms']/.15)
    row=dict(artifact=stem,case=source,seed=r.get('seed',84219),modes=m,teeth=k,branches=p,n=n,real_quadratures_per_tooth=1,
                programmed_parameters=n*n,simultaneous_high_spectra=m*p,high_teeth_per_spectrum=2*k-1,
                high_span_THz=(2*k-2)*c.get('spacing_ghz',25.)/1000,scope='returned W' if c['reads']>1 else ('fresh independent W' if direct else 'direct pump, fixed W'),
                programmed_residence=c['reads'],calls=calls,streams=streams,complete_residence=c['reads']==1 or calls>=c['reads'],
                numerical_fit_probes_per_program=probes,full_coupled_3wave_walk=bool(c.get('walk_ps',0) or c.get('idler_walk_ps',0)),
                photons_native=c['bright'],soa_nominal_db=c['gain_db'],nsp=c['nsp'],slope=c['slope'],slow_edge_ps=c.get('read_gate_ps',0.),
                delay_fs=c.get('delay_jitter_fs',0.),pump_launch_jitter_fs=c.get('pump_launch_jitter_fs',0.),
                pump_return_jitter_fs=c.get('pump_return_jitter_fs',0.),ports_db=c['port_db'],lap_db=c['lap_db'],
                route=c.get('route','block'),common_bus=c.get('common_bus','none'),shared_modal_return=c.get('paired_return',False),
                temporal_rotor=c.get('temporal_rotor',False),physical_guides=m*p,
                flight_and_timing=bool(f['positive_flight'] and cl['pass_signal_packet'] and cl['pass_idler_packet']),
                signal_margin_ps=cl['signal_margin_ps'],least_signal_flight_slack_mm=f['shortest_signal_free_mm'],
                site_floor_mm2=a['counted_area_mm2'],footprint_mm2=f['nominal_occupied_optical_mm2'],individual_coils_mm2=u['nominal_occupied_optical_mm2'],
                rate_Gvec_s=rate,TOPS=tops,TOPS_per_cell_mm2=tops/f['nominal_occupied_optical_mm2'],
                core_fj=max(s['fj_mac'],t['fj_mac']),first_rms=s['full_rms'],cascade_rms=t['full_rms'],quality_index=quality,
                first_native_rms=s['native_rms'],cascade_native_rms=t['native_rms'],
                first_p95=s.get('p95_vector_full_rms'),cascade_p95=t.get('p95_vector_full_rms'),
                first_min_local_db=s['min_local_gain_db'],second_min_local_db=t['min_local_gain_db'],
                min_local_db=min(s['min_local_gain_db'],t['min_local_gain_db']),physical_gate_pulses=loads['driver_schedule']['device_pulses'],
                gate_1V_pj=e['gate_pj_per_vector'],core_gate_1V_fj=e['core_plus_gates_fj'],core_gate_2_2V_fj=e22['core_plus_gates_fj'],
                remaining_all_DC_mW_at_10=e['remaining_for_all_DC_mW_at_10fJ'],remaining_equal_SOA_mW=e['remaining_each_bare_SOA_mW_if_equal'],
                ideal_carrier_storage_decay_additional_fj=power_floor(r),input_wall_fj_if_new_25pct=c['bright']*HPJ*1000/(.25*n))
    if 'area_and_parts' in r and r.get('real_n')==2*n:
        z=r['area_and_parts'];nr=r['real_n'];gj=z['gate_pj_1V'];dc=r['all_rail_DC_headroom_mW_10fJ']
        baseline=row['ideal_carrier_storage_decay_additional_fj']
        row.update(n=nr,real_quadratures_per_tooth=2,programmed_parameters=nr*nr,simultaneous_high_spectra=2*m*p,
                   physical_guides=z['physical_dfg_guides'],site_floor_mm2=z['area_site_floor_mm2'],flight_and_timing=z['return_geometry_ok'],
                   footprint_mm2=z['nominal_occupied_optical_mm2'],individual_coils_mm2=z['nominal_occupied_optical_mm2']+2*(u['nominal_occupied_optical_mm2']-f['nominal_occupied_optical_mm2']),
                   TOPS=z['TOPS'],TOPS_per_cell_mm2=z['TOPS']/z['nominal_occupied_optical_mm2'],
                   physical_gate_pulses=z['physical_gate_pulses_per_vector'],gate_1V_pj=gj,
                   core_gate_1V_fj=r['core_with_1V_gate_fj'],core_gate_2_2V_fj=row['core_fj']+4.84*gj*1000/nr**2,
                   remaining_all_DC_mW_at_10=dc,remaining_equal_SOA_mW=dc/m,
                   ideal_carrier_storage_decay_additional_fj=None if baseline is None else baseline/4,
                   input_wall_fj_if_new_25pct=c['bright']*HPJ*1000/(.25*nr))
    row['material_model']='scalar EIM plus source-specific phase matching' if 'source_card' in r or 'bank_source_card' in r else 'phenomenological normalized conversion slope'
    row['bank_center_slope_at_25GHz']=r.get('bank_center_slope_at_25GHz',c['slope'])
    row.update(carrier_budget(c,r,row['n'],row['gate_1V_pj']))
    for field in ('full_ideal_carrier_plus_pump_gate_fj','hybrid_12pct_work_ideal_storage_fj','maximum_full_terminal_rail_mW_at_10'):row.setdefault(field,None)
    return row

def qualified(x,tier):
    if not x['flight_and_timing'] or x['scope']!='returned W' or x['nsp']<1.59 or x['ports_db']<1.39:return False
    if tier=='fully returned':return x['complete_residence'] and x['calls']>=32 and x['artifact'] in HOLD
    return True

def panel(rows):
    out=[]
    for stage in ('fully returned','including pilot'):
        for qual,err1,err2,gain in [('10/15',.100,.150,-.10),('10.5/15.5',.105,.155,-.25),('12.5/18',.125,.18,-.25),('available',float('inf'),float('inf'),-float('inf'))]:
            for area in (50.,100.):
                for measure in ('site_floor_mm2','footprint_mm2'):
                    z=[x for x in rows if qualified(x,stage) and x[measure]<=area and x['first_rms']<=err1 and x['cascade_rms']<=err2 and x['min_local_db']>=gain]
                    if not z:
                        out.append(dict(evidence=stage,precision=qual,area_mm2=area,area_model=measure,cases=0));continue
                    large=max(z,key=lambda x:(x['n'],-x['core_gate_1V_fj']));dense=max(z,key=lambda x:math.floor(area/x[measure])*x['TOPS']);eco=min(z,key=lambda x:x['core_gate_1V_fj'])
                    mini=lambda x:{k:x[k] for k in ('case','artifact','n','teeth','modes','branches','first_rms','cascade_rms','min_local_db','core_fj','core_gate_1V_fj','TOPS','site_floor_mm2','footprint_mm2','remaining_all_DC_mW_at_10','ideal_carrier_storage_decay_additional_fj')}
                    out.append(dict(evidence=stage,precision=qual,area_mm2=area,area_model=measure,cases=len(z),max_native_single=mini(large),
                                best_population=dict(**mini(dense),instances=math.floor(area/dense[measure]),aggregate_TOPS=math.floor(area/dense[measure])*dense['TOPS']),minimum_core_and_gates=mini(eco)))
    return out

def write():
    rows=[]
    for stem,r in records(HOLD+PILOT):
        x=summary(stem,r)
        if x:rows.append(x)
    csv_path=HERE/'portfolio.csv';tmp=csv_path.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(csv_path)
    z=dict(updated_utc=datetime.now(timezone.utc).isoformat(),cases=len(rows),conventions='All spatial rails carry adjacent, simultaneously occupied WDM teeth. Signed real arbitrarily programmable matrices, random row-normalized dense holdouts. Timing and optical flight required even for site-strip area. Including pilot rows can be based on six vectors and simplified material response.',capacity_and_density=panel(rows))
    pa=HERE/'portfolio.json';tmp=pa.with_suffix('.tmp');tmp.write_text(json.dumps(z,indent=1,allow_nan=False)+'\n');tmp.replace(pa)
if __name__=='__main__':write()
