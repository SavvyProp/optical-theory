"""Wall-clock refinement with matched geometry/clock and competing physics classes.

Every physical trial retains its seed, settings, matrix evidence, layout and
multiobjective cost. Search uses independent calibration/validation input sets
and mutates energy/precision/density/large-width parents separately. Slower
independent held-out cohorts run from their frozen configuration files.
"""
import argparse,datetime,gzip,json,math,random,time,warnings,hashlib
from pathlib import Path
import numpy as np
from physical_search import options,dimensions,FACTORY,HERE
from material_taper import MaterialTaper
from tapered_fit import TaperedFit
from loaded_fit import LoadedTaper
from slipping_ring import SlippingRing
from fitted_slip import FittedSlip
from material_slip import MaterialSlip
from local_area import local
from tile_packet import replay


def choose_family(i,broad,extra):
    # Balance wall time: one material-aware solve is much more expensive than
    # a short 25-GHz pilot, but every broad-family cohort remains in rotation.
    q=i//8;t=i%8
    if t<5:return broad[(5*q+t)%len(broad)]
    if t<7:return extra[(2*q+t-5)%len(extra)]
    return extra[q%len(extra)]


def newpl():
    common=dict(m=8,k=8,stride=13,den=8,guard=0,pitch=25.,steps=4,slices=2,cg_steps=8,cg_extra_bins=4,
            ridge=.002,slope=.032,loaded_epochs=1,loaded_step=.60,filter_style='butter',nsp=1.,sat_pj=30.,reads=96,port_db=.6,lap_db=.15,awgr_db=1.8,awgr_xt_db=-13.,pump_db=1.8,coupler=.85,
            wrapper='circular',device_seed=701,model_clear=True,reset_db=45.,native_edge_ps=1.5,edge_ps=1.5,
            output_shutter_edge_ps=1.5,wrap_edge_ps=.5,router_calibration=True,order=5,after_order=4,
            bwp=2.,brightness=180000.,gain=28.,trim=.40,phase_loss_db=.05,cap=516,pump_cap=516,gate_mm=1.9,
            pack=2,clock_ps=200.,max_coupling=3.,train_vectors=6)
    general=dict(gain=[24.5,26.,27.,27.5,28.,28.5,29.],trim=[.15,.3,.45,.6,.85],brightness=[150000.,180000.,210000.,250000.,300000.,380000.],
            order=[3,4,5,6],after_order=[2,3,4,5],bwp=[1.,1.5,2.,3.],post_bwp=[1.,2.,3.,4.],
            cg_steps=[6,10,14],loaded_step=[.45,.70,.88],native_edge_ps=[.7,1.5,2.5,4.],
            gate_mm=[1.9,4.],clock_ps=[160.,200.,240.],pack=[1,2,3],ridge=[.0001,.0005,.002,.006],
            spectral_phase=[0.,.43,1.2])
    out={}
    def put(name,fixed={},axes={}):
        out[name]=dict(fixed={**common,**fixed},axes={**{k:v for k,v in general.items() if k not in fixed},**axes})
    front=json.loads((HERE.parent/'intermodal/frontier.json').read_text())['best']
    # Freeze the primary scalar geometry plus weak-spectrum provenance for this generation.
    for m in [8,10]:
        for env in ['projection','demonstrated-mux-proxy']:
            name=f'{m}x{m}-stride13-25.0-{env}';rec=front[name]
            for nf in [1.,2.3]:
                prec=rec['coupon'];levels=[rec['pair_mux_db']]
                opts=[{**prec,'length_mm':l,'segments':j,'native_mux_db':mu} for l in [3.,4.5,6.,7.5,9.,11.] for j in [1,2,3] for mu in levels]
                put(f'modal taper M{m} {env} nsp{nf}',dict(family='material-taper',m=m,k=m,stride=13,den=m,nsp=nf,geometry_index=rec['geometry_index'],modal_reverse=rec['reverse']),
                     dict(coupon=opts,material_tap=[.55,.75,1.],isolation_db=[36.,42.,52.],facet_offset=[.05,.2,.4],pump_db=[1.8,3.],wrapper=['circular','duplicate'],loaded_epochs=[0,1]))
    typeii=[dict(length_mm=L,segments=J,native_db_cm=.5,high_db_cm=1.,reset_native_db=.12,reset_high_db=.2,eta=5.6,reset_fraction_error=.02) for L in [4.,6.,8.,10.,12.] for J in [1,2,3]]
    for m in [8,10]:
        put(f'typeII taper M{m}',dict(family='material-taper',m=m,k=m,stride=13),dict(coupon=typeii,nsp=[1.,1.6,2.3],material_tap=[.65,1.],isolation_db=[36.,48.],wrapper=['circular','duplicate'],loaded_epochs=[0,1]))
    for m,k in [(4,8),(6,6),(8,8),(8,16),(10,10),(12,12)]:
        for nf in [1.,2.3]:
            put(f'field taper M{m} K{k} nsp{nf}',dict(family='taper',m=m,k=k,den=m,nsp=nf,pitch=12.5 if m==12 else 25.),dict(stride=[s for s in [m+1,m+3,m+5,m+7,2*m+1] if math.gcd(m,s)==1],loaded_epochs=[0,1],wrapper=['circular','duplicate','direct'],slope=[.008,.032],filter_style=['butter','fir'],fir_stage_db=[.2,.5,.8],pre_depth=[1,2],post_depth=[1,2]))
    for m,k in [(4,8),(6,6),(8,8),(10,10)]:
        put(f'fixed-slip M{m} K{k}',dict(family='slip',m=m,k=k,wrapper='duplicate',cg_steps=0,loaded_epochs=0),dict(stride=[s for s in [m+1,m+3,m+5] if math.gcd(m,s)==1],guard=[4,8,12,20,m*(m+5)],den=[m,m+1,2*m+1,k],wrap_edge_ps=[0.,.5,1.5],nsp=[1.,2.3],slope=[.008,.032]))
    common_modal=front['2x32-stride0-25.0-projection']['coupon']
    for m,k in [(2,32),(4,16),(4,32),(2,64)]:
        for which in ['fitted-slip','material-slip']:
            fixed=dict(family=which,m=m,k=k,stride=0,native_common=True,seam=True,den=k,guard=k,wrapper='duplicate',cut_mode='single slow link',pitch=25.)
            dim=dict(lap_db=[.05,.10,.15,.25],wrap_edge_ps=[.3,.8,1.5],cg_steps=[5,8,12],loaded_epochs=[0,1],nsp=[1.,1.6,2.3],
                rail_phase=[0.,np.pi/m],spectral_phase=[0.,np.pi/k],cross_phase=[0.,2*np.pi/max(m,k)])
            if which=='material-slip':
                dim.update(coupon=[{**common_modal,'length_mm':l,'segments':j,'native_mux_db':mu} for l in [2.,3.,4.5,6.] for j in [1,2] for mu in [.1,.35,.8]],
                    material_tap=[.25,.40,.55,.75,1.],bypass_db=[.015,.025,.05],isolation_db=[36.,42.,50.])
            put(f'{which} common M{m}K{k}',fixed,dim)
    return out


def price(c):
    family=c['family']
    if family=='base' and c.get('rx') in ('duplicate','circular'):return None
    if family=='bus':return None # Geometry has separate coarse-bank ledger.
    # Non-time-wrapped FIR finite models are explicitly retained as footprint
    # sensitivities when their physical FIRs have not been priced pole by pole.
    r=local({**c,'family':'slip'} if family in ('material-slip','fitted-slip') else c)
    if r is None or not r['schedule_ok']:raise ValueError('Clock/register site geometry infeasible')
    return {k:r[k] for k in ('estimated_area_mm2','area_complete','useful_TOPS','TOPS_mm2','installed_TOPS_50','installed_TOPS_100','issue_ps','charged_static_mW_per_fJ_MAC','terminated_controls_onevolt_fJ_MAC','terminated_controls_halfvolt_fJ_MAC','guide_transits','useful_MACs_per_guide')}


def main(until,seed):
    end=datetime.datetime.fromisoformat(until).timestamp();start=time.time();rng=random.Random(seed)
    b=options();new=newpl();names={**b,**new};fam={**FACTORY,'material-taper':MaterialTaper,'taper':LoadedTaper,'slip':SlippingRing,'material-slip':MaterialSlip,'fitted-slip':FittedSlip}
    paths=['campaign_refine.py','physical_search.py','local_area.py','slipping_ring.py','material_taper.py','material_tile.py','tapered_fit.py','loaded_fit.py','tile_packet.py','finite_compile.py','fitted_slip.py','material_slip.py','partial_fine.py']
    shas={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in paths}
    import zipfile
    with zipfile.ZipFile(HERE/'refinement-v2-source.zip','w',compression=zipfile.ZIP_DEFLATED) as frozen:
        for sf in sorted(HERE.glob('*.py')):frozen.write(sf,sf.name)
    (HERE/'refinement-v2-provenance.json').write_text(json.dumps(dict(start=start,end=end,seed=seed,panels=names,sha256=shas),indent=1))
    elites={p:dict() for p in names};prior=json.loads((HERE/'physical-v2-state.json').read_text())['elite'];n=bad=0;accepted=0
    logs=gzip.open(HERE/'refinement-v2-trials.jsonl.gz','at',compresslevel=3)
    def write():
        fn=HERE/'refinement-v2-state.tmp';fn.write_text(json.dumps(dict(start=start,now=time.time(),until=until,trials=n,accepted=accepted,excluded=bad,elite=elites),separators=(',',':')));fn.replace(HERE/'refinement-v2-state.json');logs.flush()
    while time.time()<end:
        name=choose_family(n,list(b),list(new));spec=names[name];fixed=spec['fixed'];axes=spec['axes'];ec=elites[name]
        z={**fixed,**{k:rng.choice(v) for k,v in axes.items()}}
        if (ec or prior.get(name)) and rng.random()<.70:
            pars=rng.choice(list(ec.values()))['config'] if ec and (not prior.get(name) or rng.random()<.8) else rng.choice(prior[name])['config']
            z.update({k:pars[k] for k in axes if k in pars and rng.random()<.78})
        n+=1;t=time.monotonic();sd=rng.randint(1,2**31-1)
        try:
            z['samples']=dimensions(z);z['max_coupling']=3.
            if z['family'] in ['material-slip','fitted-slip']:
                z['samples']=math.ceil(max(128,4*z['k']+24)/z['k'])*z['k']
            if z['family']=='slip':
                unit=z['m']*z['den'];z['samples']=math.ceil(z['samples']/unit)*unit
            if z['family'] in ['material-taper','taper','material-slip','fitted-slip']:z['output_shutter_edge_ps']=z['native_edge_ps']
            z.setdefault('pack',2);z.setdefault('gate_mm',1.9);z.setdefault('clock_ps',200.)
            g=price(z)
            if g:z['issue_ps']=g['issue_ps']
            with warnings.catch_warnings(),np.errstate(over='raise',invalid='raise'):
                warnings.simplefilter('ignore',RuntimeWarning);r=replay(z,sd,4,1,factory=fam[z['family']])
            json.dumps(r,allow_nan=False)
            a,aa=r['stage'];energy=max(a['core_fJ_per_MAC'],aa['core_fJ_per_MAC']);e1=a['ratio_full_field_rms'];e2=aa['ratio_full_field_rms'];gain=min(a['min_local_gain_db'],aa['min_local_gain_db'])
            guard=180*max(0.,e1-.10)+110*max(0.,e2-.15)+8*max(0.,-.1-gain)
            ar=g['estimated_area_mm2'] if g else None;density=g['TOPS_mm2'] if g else None
            scores=dict(balanced=energy+guard,precision=60*e1+40*e2+.05*energy,
                 density=guard+.25*energy+(1/max(1e-8,density) if density else 0),
                 area50=guard+.18*energy+((max(0.,ar-50)*.23) if ar else 0),
                 area100=guard+.18*energy+((max(0.,ar-100)*.23) if ar else 0))
            row=dict(t=time.time(),trial=n,seed=sd,panel=name,config=z,geometry=g,wall_s=time.monotonic()-t,score=scores,result={k:v for k,v in r.items() if k!='settings'});accepted+=1
            for role,score in scores.items():
                if role not in ec or score<ec[role]['score']:
                    ec[role]=dict(seed=sd,score=score,trial=n,config=z,metrics=[energy,e1,e2,gain,ar,density])
        except (ArithmeticError,ValueError,np.linalg.LinAlgError,RuntimeError) as err:
            bad+=1;row=dict(t=time.time(),trial=n,seed=sd,panel=name,config=z,excluded=str(err),wall_s=time.monotonic()-t)
        logs.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        if n%10==1:write()
    write();logs.close();(HERE/'refinement-v2-completion.json').write_text(json.dumps(dict(start=start,finish=time.time(),until=until,trials=n,accepted=accepted,excluded=bad),indent=1))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--until',required=True);ap.add_argument('--seed',type=int,default=94118317);a=ap.parse_args();main(a.until,a.seed)
