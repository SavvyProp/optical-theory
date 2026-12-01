"""Native matrix width and throughput density for genuinely bidirectional banks."""
import csv,gzip,json,math
from pathlib import Path
from stationary_geometry import geometry
from stationary_capacity import estimate
from duplex import area,physical_timing
HERE=Path(__file__).resolve().parent
def run():
    best={};seen=0;rows=0;dest=HERE/'duplex-capacity-census.csv.gz'
    with gzip.open(dest,'wt',compresslevel=3,newline='') as f:
      writer=None
      for h in range(1,9):
       for L in range(1,9):
        B=(h*h*L+1)//2
        if B*(1.25+.70+.20+.475)+h*1.85>100 or h*h*L<2:continue
        for F in sorted({k for k in range(16,259) if k%L==0 and (k%8==0 or k>=244 or k in (63,72,84,90,96,108,120,126,180,196,225))}):
         for pitch in (12.5,16.,20.,25.,32.,50.,100.,200.):
          if (2*F-2)*pitch>6500:continue
          for g in sorted({1,L,2 if L%2==0 else 1}):
           for clock in (120.,160.,200.,220.,240.,280.,320.,400.):
            r=[]
            for streams in range(1,7):
                q=geometry(h,L,F,g,pitch,clock,1.9,streams)
                if not q or not q['schedule_ok'] or not q['uniform_starts']:continue
                tt=physical_timing(q,'synchronous-traveling')
                if tt['ok']:r.append((q,tt))
            if not r:continue
            q,tt=max(r,key=lambda v:v[0]['useful_TOPS']);gg=area(q,'reciprocal-shared-gate')
            if gg['area_mm2']>100:continue
            hN=h*F;s=estimate(h,L,F,pitch,F//L)
            rec=dict(H=h,L=L,F=F,radix=g,n=hN,pitch_GHz=pitch,source_pump_teeth=2*F-1,native_distinct_teeth=F,occupied_native_spatial_teeth=hN,
                area=gg['area_mm2'],clock_ps=clock,streams=q['streams'],issue_ps=q['issue_ps'],useful_TOPS=q['useful_TOPS'],density=gg['intrinsic_TOPS_per_mm2'],
                guides=B,directional_banks=h*h*L,visits=F//L,productive_MAC_per_guide_traversal=gg['MAC_per_guide_transit'],
                physical_gate_guard_ps=tt['remaining_guide_guard_ps'],**s)
            if writer is None:writer=csv.DictWriter(f,rec);writer.writeheader()
            writer.writerow(rec);rows+=1
            for A in (50,100):
             if rec['area']>A:continue
             for tier,z in [('geometric',0.),('weak-96',s['steady_96_core_fj']),('weak-fresh',s['fresh_core_fj'])]:
              if z>=10:continue
              for cls,valid in [('all',True),('spatial',h>1)]:
               if not valid:continue
               for ax,sc in [('native-width',(hN,rec['density'])),('density',(rec['density'],hN)),('installed-rate',(math.floor(A/rec['area'])*rec['useful_TOPS'],hN))]:
                k=f'{A} {cls} {tier} {ax}'
                if k not in best or sc>best[k][0]:best[k]=(sc,rec)
       tmp=HERE/'duplex-capacity-census.tmp';tmp.write_text(json.dumps(dict(rows=rows,through_H=h,stage='geometry-and-order-model',profiles='Reciprocal 1.9 mm, both optical directions, full 28 ps reverse RF/guide aperture charged. L<=8, F<=258, peak pump span <=6.5 THz.',best={k:v[1] for k,v in best.items()}),separators=(',',':'))+'\n');tmp.replace(HERE/'duplex-capacity-census.json')
    print(rows)
if __name__=='__main__':run()
