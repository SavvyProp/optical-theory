"""Evidence-guided search over the new physical circuits of the second two hours."""
import argparse,datetime,gzip,hashlib,json,math,random,time,warnings,zipfile
from pathlib import Path
import numpy as np
from tile_packet import HERE,replay
from taper_holdout import BASE
from source_frontend import SourceTaper
from material_taper import MaterialTaper
from resident_tours import ResidentTaper,ResidentMaterial
from fitted_slip import FittedSlip
from frozen_physics import cases as historical
from stream_amp import StreamAmp
from serial_layout import unrolled
from measured_pitch import offset_records
from twin_band import TwinBand,geometry as spectral_geo
from temporal_twin import TemporalTwin,geometry as time_geo
from iq_pair import replay as IQ_replay
from temporal_study import panel as temporal_panel
from local_area import local,V_MM_PER_PS


def panels():
    old=historical();base={**BASE,'family':'taper','gate_mm':1.9,'pack':2,'cg_steps':7,'loaded_epochs':1,'return_calibration':'nominal','strict_source':True,'max_coupling':3.}
    axes=dict(gain=[22.,24.,25.5,27.,28.5,29.],brightness=[45000.,65000.,90000.,120000.,160000.,200000.,280000.],nsp=[1.,1.6,2.3],deployment_trim_db=[-.10,0.,.15,.28,.45],
        cg_steps=[5,9,13],loaded_epochs=[0,1],reads=[1,96,512],tours=[1,2,3,4,6],coupler=[.50,.72,.85,.92],lap_db=[.08,.15,.25],slope=[.008,.016,.032])
    out={}
    def put(name,kind,c,axes):out[name]=(kind,c,axes)
    put('coherent independent tours','source',base,axes)
    put('within-vector resident tours','resident',{**base,'pack':1},dict(axes,tours=[2,3,4,6,8]))
    coupon=json.loads((HERE/'intermodal-staggered-early.json').read_text())[0]['loaded']['settings']['coupon']
    modalaxis=dict(axes);modalaxis.pop('slope');modalaxis.update(tours=[1,2,3],material_tap=[.5,.72,1.],length_mm=[2.5,3.5,4.5,6.,7.],native_mux_db=[.1,.40,.8],pump_db=[1.08,1.8,3.])
    put('matched grating repeated tours','material',{**base,'family':'material-taper','stride':13,'samples':256,'cg_extra_bins':3,'coupon':coupon,'isolation_db':42.,'slices':2,'steps':4},modalaxis)
    for r in offset_records():
        pitch=r['pitch'];k=r['k'];offs=r['offsets'];F=max(offs)+k-1;ext=max(0,min(4,math.floor(6500/(2*pitch)-F)))
        opts={**base,'k':k,'stride':1,'offsets':offs,'pitch':pitch,'samples':max(128,2*F+3*k+32),'awgr_db':1.2 if pitch==100 else 1.8,'awgr_xt_db':-15.5 if pitch==100 else -13.,'cg_extra_bins':ext,'pump_cap':516}
        put(f'actual pitch {pitch}GHz K{k} depth{r["depth"]}','source',opts,dict(axes,tours=[1,2],guard=[0,1,2,3],den=[k,k+2,2*k],order=[4,6,8],after_order=[3,5],bwp=[1.,1.6,2.2],native_edge_ps=[.45,.75,1.2],edge_ps=[.75,1.5]))
    put('unrolled continuous stream','stream',base,dict(axes,tours=[1],unroll=[1,2,4,8],fast_fraction=[0.,.5,.9],alpha_H=[0.,1.,2.],fiber_roundtrip_ps=[0.,500.,1000.,2000.],feed_issue_ps=[60.,80.,120.],int_link_db=[.05,.12,.25]))
    for name,c,cls in old:
        if name not in ['fixed-slip M4K16 flat','fixed-slip M2K32 flat','fixed-slip M4K32 flat']:continue
        put(name,'slip',c,dict(gain=[24.,26.,28.,29.],brightness=[80000.,130000.,180000.,260000.,360000.],nsp=[1.,1.6,2.3],lap_db=[.05,.1,.15,.25],pump_db=[1.08,1.8,3.],
               deployment_trim_db=[0.,.2,.45,.65],loaded_epochs=[0,1],cg_steps=[6,9],reads=[1,96,512]))
    up=next(temporal_panel())[1]
    ii=dict(image_conversion=[.4,.55,.7,.85,1.05],image_slope=[.032,.12,.40],image_return_db=[.5,1.08,2.],brightness=[65000.,100000.,150000.,220000.],gain=[24.,26.,27.5,28.5],nsp=[1.,1.6,2.3],
        joint_epochs=[0,1],cg_steps=[5,8,12],deployment_trim_db=[0.,.2,.4],reads=[1,96,512],loaded_step=[.5,.75],stride=[13,15],native_edge_ps=[.8,1.5,2.],order=[4,6,8],bwp=[1.,1.6,2.2])
    put('temporal widely-linear native','temporal',up,ii)
    put('spectral widely-linear native','twin',{**up,'temporal_iq':False,'image_gap_bins':14,'samples':640,'cg_extra_bins':3},dict(ii,stride=[9,11,13,15],pitch=[12.5,16.,20.,25.],image_gap_bins=[14,18,24],cg_extra_bins=[2,3,4]))
    return out


def build(kind,c):
    c=c.copy();c['output_shutter_edge_ps']=c.get('native_edge_ps',1.5)
    if 'length_mm' in c:
        cu={**c['coupon'],'length_mm':c.pop('length_mm'),'segments':1,'native_mux_db':c.pop('native_mux_db')};c['coupon']=cu
    if kind=='stream':
        L=c['unroll'];c['clock_ps']={1:200.,2:200.,4:320.,8:550.}[L];c['pack']={1:3,2:3,4:4,8:1}[L]
        c['link_loss_db']=[c['lap_db'] if t%L==L-1 else c['int_link_db'] for t in range(7)];c['model_clear']=L<8
        g=unrolled(c);c.update(issue_ps=g['issue_ps'],issue_pattern_ps=g['issue_pattern_ps'],reservoir_interleave=g['fiber_mask_copies']);return c,g,StreamAmp
    if kind in ('twin','temporal'):
        g=(time_geo if kind=='temporal' else spectral_geo)(c);c['issue_ps']=g['issue_ps'];return c,g,TemporalTwin if kind=='temporal' else TwinBand
    g=local(c)
    if not g or not g['schedule_ok']:raise ValueError('Clock cannot support declared waveform')
    if kind=='resident':
        t=(c['tours']+1)*c['m']*c.get('clock_ps',200.);n=g['N'];ar=g['estimated_area_mm2'];g.update(issue_ps=t,useful_TOPS=2*n*n/t,TOPS_mm2=2*n*n/t/ar,Gvector_s=1000/t)
    c['issue_ps']=g['issue_ps'];return c,g,{'source':SourceTaper,'resident':ResidentTaper,'material':MaterialTaper,'slip':FittedSlip}[kind]


def compact(g):
    area=g.get('estimated_area_mm2',g.get('site_area_mm2',g.get('area_mm2')));tops=g.get('useful_TOPS',g.get('useful_real_TOPS'))
    return dict(estimated_area_mm2=area,issue_ps=g['issue_ps'],useful_TOPS=tops,TOPS_mm2=tops/area,installed_TOPS_50=int(50/area)*tops,installed_TOPS_100=int(100/area)*tops)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--until',required=True);ap.add_argument('--seed',type=int,default=56800713);args=ap.parse_args();until=datetime.datetime.fromisoformat(args.until).timestamp();start=time.time();rng=random.Random(args.seed)
    P=panels();elite={p:{} for p in P};n=good=bad=0;path=HERE/'semantic-v3-trials.jsonl.gz';st=HERE/'semantic-v3-state.json'
    with zipfile.ZipFile(HERE/'semantic-v3-source.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(HERE.glob('*.py')):z.write(p,p.name)
        for p in sorted(HERE.glob('*.c')):z.write(p,p.name)
    shas={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')};(HERE/'semantic-v3-provenance.json').write_text(json.dumps(dict(start=start,end=until,seed=args.seed,panels=P,sha256=shas),indent=1))
    def save():
        t=HERE/'semantic-v3-state.tmp';t.write_text(json.dumps(dict(start=start,updated=time.time(),until=until,trials=n,accepted=good,excluded=bad,elite=elite),separators=(',',':')));t.replace(st)
    with gzip.open(path,'at',compresslevel=3) as f:
        while time.time()<until:
            if n%4==0:name=rng.choice(['temporal widely-linear native','spectral widely-linear native','coherent independent tours','within-vector resident tours','matched grating repeated tours','unrolled continuous stream'])
            else:name=list(P)[n%len(P)]
            kind,base,axis=P[name];cfg={**base,**{k:rng.choice(v) for k,v in axis.items()}};n+=1;seed=rng.randint(1,2**31-1);t=time.time();proposal=cfg.copy()
            if elite[name] and rng.random()<.72:
                before=rng.choice(list(elite[name].values()))['proposal']
                for k in axis:
                    if k in before and rng.random()<.76:proposal[k]=before[k]
            try:
                c,layout,factory=build(kind,proposal);g=compact(layout)
                with warnings.catch_warnings(),np.errstate(over='raise',invalid='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning)
                    r=IQ_replay(c,seed,5,factory=factory) if kind in ('twin','temporal') else replay(c,seed,12 if kind=='stream' else 5,1,factory=factory)
                stage=r['stage'];energy=max(s.get('core_fJ_per_real_MAC',s.get('core_fJ_per_MAC')) for s in stage);e=[s.get('full_field_rms',s.get('ratio_full_field_rms')) for s in stage];gain=min(s['min_local_gain_db'] for s in stage)
                guard=165*max(0,e[0]-.10)+110*max(0,e[1]-.15)+12*max(0,-.10-gain);scores=dict(balanced=energy+guard,precision=65*e[0]+35*e[1]+.025*energy,area=energy*.15+guard+g['estimated_area_mm2']*.045,density=energy*.15+guard+1/g['TOPS_mm2'])
                row=dict(trial=n,seed=seed,t=time.time(),family=name,kind=kind,proposal=proposal,geometry=g,result={k:v for k,v in r.items() if k!='settings'},scores=scores,wall_s=time.time()-t);json.dumps(row,allow_nan=False);good+=1
                # Fresh and repeated matrices have distinct optimizers.
                for role,score in scores.items():
                    key=f'{role}-'+('fresh' if c['reads']==1 else 'resident')
                    if key not in elite[name] or elite[name][key]['score']>score:elite[name][key]=dict(proposal=proposal,score=score,metrics=[energy,*e,gain,g['estimated_area_mm2'],g['TOPS_mm2']],trial=n,seed=seed)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError,RuntimeError) as exc:
                bad+=1;row=dict(trial=n,seed=seed,t=time.time(),family=name,kind=kind,proposal=proposal,excluded=str(exc),wall_s=time.time()-t)
            f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');f.flush();save()
    save();(HERE/'semantic-v3-completion.json').write_text(json.dumps(dict(start=start,end=time.time(),deadline=until,trials=n,accepted=good,excluded=bad),indent=1))
if __name__=='__main__':main()
