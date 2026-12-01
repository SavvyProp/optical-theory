"""Continuous semantic-family and numerical optimization of fully stationary MVMs.

Mutation favors completed low-energy, equal-precision, high-density records.
Every native spatial port carries F independent frequencies and every candidate
implements the full (HF)^2-coefficient matrix with the same optical ports.
"""
import argparse,datetime,gzip,json,random,time,math
from pathlib import Path
from stationary_run import setup
from banked_star import replay
HERE=Path(__file__).resolve().parent
DIMS={
  'one-64':(1,64,25.,[2,4,8]),'one-128':(1,128,25.,[2,4,8]),'one-180':(1,180,18.,[3,4,5,6]),
  'two-32':(2,32,50.,[1,2,4]),'two-64':(2,64,25.,[1,2,4,8]),'four-32':(4,32,25.,[1,2,4]),
  'four-32-fast':(4,32,100.,[1,2]),'two-64-fast':(2,64,50.,[2,4]),'three-64':(3,64,25.,[1,2,4]),
  'two-96':(2,96,25.,[2,3,4,6]),'two-128':(2,128,25.,[2,4,8]),'one-224':(1,224,14.5,[4,7,8]),
  'one-256':(1,256,12.5,[4,8]),'two-160':(2,160,20.,[2,4,5,8]),'four-64':(4,64,25.,[1,2]),
  'three-96':(3,96,25.,[1,2,3]),'two-192':(2,192,16.5,[3,4,6]),'two-256':(2,256,12.5,[2,4,8]),
}
def run():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='stationary-search');ap.add_argument('--seed',type=int,default=891497);ap.add_argument('--class',dest='cls',default='small');a=ap.parse_args()
    status=HERE/(a.name+'-state.json');log=HERE/(a.name+'.jsonl.gz');end=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    prev=json.load(status.open()) if status.exists() else {};n=prev.get('trials',0);bests=prev.get('best',{});rg=random.Random(a.seed+191*n)
    fam=[f for f,(h,F,p,l) in DIMS.items() if ((a.cls=='small' and h*F<=192) or (a.cls=='large' and h*F>=192))]
    while time.time()<end:
        f=fam[n%len(fam)];h,F,pitch,lanes=DIMS[f];elite=bests.get(f,[]);prior=rg.choice(elite)['options'] if elite and rg.random()<.70 else {}
        axes=dict(L=lanes,g=[1,2,3,4,5,6,7,8],profile=['locked','nominal','port-proxy'],gain_db=[23.,25.5,27.,28.5,30.],trim_db=[.10,.25,.4,.6],
            sat_pj=[45.,70.,120.],band_pad=[3.,7.,13.,20.],band_order=[3,4,5],clock=[120.,160.,200.,240.],fit_steps=[0,2,4],
            output_shutter_ps=[.25,.5,.85],chirp=[0.,.173,.37],slices=[3],fit_guard=[0,2,4],fit_reg=[.015,.04,.1],
            edge_ps=[.75,1.5,3.],return_db=[.8,1.08,1.6],u_ret=[.78,.84,.89,.93],nsp=[1.,1.25])
        dec={k:(prior[k] if k in prior and prior[k] in opts and rg.random()<.72 else rg.choice(opts)) for k,opts in axes.items()}
        L=dec['L'];choices=[z for z in range(1,L+1) if L%z==0 and z<=8];dec['g']=g=dec['g'] if dec['g'] in choices else rg.choice(choices)
        s=rg.randrange(99017,2**29);row=dict(trial=n,family=f,options=dec,seed=s,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        try:
            opts={k:v for k,v in dec.items() if k not in ('g','profile','clock','L')};opts.update(device_seed=rg.randrange(20001,20011),fs=4*F)
            c,gg=setup(h,L,F,g,pitch,dec['profile'],clock=dec['clock'],opts=opts)
            if 2*F-1+2*c['fit_guard']>516 or (2*F-2+2*c['fit_guard'])*pitch>6500:raise ValueError('Pump support exceeds the archived tooth-count or bandwidth range.')
            r=replay(c,s,4,1);json.dumps(r,allow_nan=False);one,two=r['layers'];p=max(one['reused_core_fj'],two['reused_core_fj'])
            er1,er2=one['full_rms'],two['full_rms'];mg=min(one['min_local_gain_db'],two['min_local_gain_db'])
            sc=p+120*max(0,er1-.105)+100*max(0,er2-.155)+12*max(0,-.08-mg)
            sc+=.3/max(.02,gg['intrinsic_TOPS_per_mm2'])+.015*(gg['area_mm2']/50)
            row.update(geometry=gg,result=r,objective=sc)
            item=dict(trial=n,options=dec,score=sc,core=p,errors=[er1,er2],min_gain=mg,area=gg['area_mm2'],density=gg['intrinsic_TOPS_per_mm2'])
            elite.append(item);elite.sort(key=lambda q:q['score']);bests[f]=elite[:7]
        except (ArithmeticError,ValueError) as exc:row['rejected']=str(exc)
        with gzip.open(log,'at',compresslevel=3) as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        n+=1
        tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=n,updated=time.time(),best=bests),indent=1)+'\n');tmp.replace(status)
    status.write_text(json.dumps(dict(trials=n,updated=time.time(),finished=True,best=bests),indent=1)+'\n')
if __name__=='__main__':run()
