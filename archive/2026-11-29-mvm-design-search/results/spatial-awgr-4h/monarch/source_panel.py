"""Source quantization, direct optical weights, passive shaping and probe-free baseline."""
import json,datetime
import numpy as np
from tile_packet import HERE,replay
from taper_holdout import BASE
from source_frontend import SourceTaper


def run():
    p=HERE/'source-panel.jsonl';done=set()
    if p.exists():done={(x['case'],x['seed']) for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for seed in [72169289,63528931,58593893]:
            cases=[]
            for R in [96,1]:
                for trim in [-.16,0.,.16]:
                    for br,g,nsp in [(180000.,28.5,1.),(240000.,27.5,1.6),(320000.,26.5,2.3)]:
                        cases.append((f'no-probe R{R} B{br} nsp{nsp} trim{trim}',dict(loaded_epochs=0,reads=R,return_calibration='nominal',deployment_trim_db=trim,brightness=br,gain=g,nsp=nsp)))
            for b,ph,gain,scale in [(0,0.,0.,'global'),(3,0.,0.,'global'),(4,0.,0.,'global'),(5,0.,0.,'global'),(6,0.,0.,'global'),(8,0.,0.,'global'),(4,0.,0.,'lane'),(6,.035,.02,'global'),(6,.10,.04,'global')]:
                cases.append((f'quantized b{b} ph{ph} g{gain} {scale}',dict(source_IQ_bits=b,shaper_rms_phase=ph,shaper_rms_amplitude=gain,DAC_scale=scale,loaded_epochs=1,deployment_trim_db=.25,nsp=1.6)))
            for name,cc in cases:
                if (name,seed) in done:continue
                if seed==58593893 and ('trim0.0' not in name and 'b6 ' not in name):continue
                c={**BASE,'strict_source':True,**cc}
                try:
                    with np.errstate(over='raise',invalid='raise'):r=replay(c,seed,96,1,factory=SourceTaper)
                except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
                out.write(json.dumps(dict(case=name,seed=seed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run()
