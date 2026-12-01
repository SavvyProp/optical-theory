"""Complete native-line and site size census for the stationary family.

Separate the optimistic placement width, a constructive weak optical budget, and
actual finite, noisy holdout qualification. The weak formula includes the exact
singular-value normalization of the ideal H² bank-pair Fourier compiler.
"""
import csv,gzip,json,math
from functools import lru_cache
from pathlib import Path
from stationary_geometry import geometry
HERE=Path(__file__).resolve().parent
def estimate(h,L,F,pitch,visits,lap=.15,port=2.2,gain=27.,reads=96,ret_db=1.08,slope=.032):
    n=h*F
    # ||W||_F²=N. For every fixed (output bank,input bank) the ideal per-pump
    # matrix has squared singular value F/(H² L²). Target source duplication
    # costs 2x incident intensity, star/splitting factors are included above.
    launch=2*n*h*h*L*L/F*10**((visits*lap+port-gain)/10)/(slope*pitch/25.)
    soa=.0000001282*180000*n*(1-10**(-gain/10))/.121
    u=.84;r=10**(-ret_db/20);cold=launch/(1-u*u);warm=launch*(1-u*r)**2/(1-u*u)
    return dict(fresh_core_fj=1000*(launch/.25+soa)/n**2,steady_96_core_fj=1000*((cold+(reads-1)*warm)/reads/.25+soa)/n**2,
        direct_launch_optical_pj=launch,SOA_increment_electrical_pj=soa)
def run():
    path=HERE/'stationary-capacity-census.csv.gz';best={};count=0
    with gzip.open(path,'wt',newline='',compresslevel=3) as fp:
        writer=None
        for h in range(1,8):
            for L in range(1,9):
                if h*h*L*(1.25+.70+.20+.475)+1.85*h>100:continue
                for F in range(max(2,L),259,L):
                    for pitch in (12.5,16.,20.,25.,32.,50.,100.,200.):
                        if (2*F-2)*pitch>6500:continue
                        for g in sorted({1,min(8,L),2 if L%2==0 else 1}):
                            for clock in (120.,160.,200.,240.,280.,320.,400.):
                                qq=[geometry(h,L,F,g,pitch,clock,1.9,k) for k in range(1,7)]
                                qq=[q for q in qq if q and q['schedule_ok'] and q['uniform_starts']]
                                if not qq:continue
                                q=max(qq,key=lambda z:z['useful_TOPS'])
                                if q['area_mm2']>100:continue
                                v=dict(h=h,L=L,F=F,g=g,n=h*F,pitch_GHz=pitch,raw_pump_teeth=2*F-1,
                                    area=q['area_mm2'],clock_ps=clock,streams=q['streams'],issue_ps=q['issue_ps'],TOPS=q['useful_TOPS'],
                                    density=q['intrinsic_TOPS_per_mm2'],guides=h*h*L,visits=F//L,per_transit_MAC=F,
                                    **estimate(h,L,F,pitch,F//L))
                                if writer is None:writer=csv.DictWriter(fp,v);writer.writeheader()
                                writer.writerow(v);count+=1
                                for A in (50,100):
                                    if v['area']>A:continue
                                    for label,keep in [('all',True),('spatial',h>1),('single-bus',h==1)]:
                                        if not keep:continue
                                        for tier,cost in [('site-only',0),('weak-96-under10',v['steady_96_core_fj']),('weak-fresh-under10',v['fresh_core_fj'])]:
                                            if cost>=10:continue
                                            for objective,score in [('width',(v['n'],v['density'])),('density',(v['density'],v['n'])),('installed',(v['TOPS']*math.floor(A/v['area']),v['n']))]:
                                                key=f'{A} {label} {tier} {objective}'
                                                if key not in best or score>best[key][0]:best[key]=(score,v)
            (HERE/'stationary-capacity-census.json').write_text(json.dumps(dict(through_H=h,rows=count,best={k:s[1] for k,s in best.items()},scope='H≤7,L≤8,F≤258 with complete tooth and stated pitch/clock sweep. Width at fixed area, not array copies.'),indent=1)+'\n')
    print(count,'placed cases')
if __name__=='__main__':run()
