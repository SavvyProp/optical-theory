"""Packed I/Q calendar, multiple fiber fills, and first held-out chip settings."""
import datetime,json
import numpy as np
from tile_packet import HERE
from temporal_twin import TemporalTwin,geometry
from temporal_study import panel
from iq_pair import replay


def points():
    base=next(panel())[1]
    for P in [1,2]:
        for R in [96,1]:
            for e in [0,1]:
                for br,g,cap,eta,nf in [(110000.,27.,.55,.12,1.6),(160000.,26.,.65,.12,2.3),(110000.,26.,.55,.4,1.),(160000.,26.,.55,.032,2.3)]:
                    c={**base,'clock_ps':224. if P==2 else 200.,'time_pack':P,'reads':R,'reservoir_interleave':P,'image_copies':P,'joint_epochs':e,'image_conversion':cap,'image_slope':eta,
                          'brightness':br,'gain':g,'nsp':nf,'deployment_trim_db':.30,'cg_steps':10,'samples':320,'strict_source':True}
                    g0=geometry(c);c.update(issue_ps=g0['issue_ps'],issue_pattern_ps=g0['issue_pattern_ps'])
                    yield f'P{P} R{R} e{e} B{br} eta{eta} nf{nf}',c,g0

def main():
    p=HERE/'iq-clock-panel.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for tag,c,g in points():
            if tag in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,70198713,24,factory=TemporalTwin)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=tag,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
