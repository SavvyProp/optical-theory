"""Pump reuse with wavelength-dependent return phase on actual finite fiber packets."""
import json
from tile_packet import HERE,replay
from loaded_fit import LoadedTaper
from taper_holdout import BASE


def main():
    p=HERE/'reservoir-drift.jsonl';done=set()
    if p.exists():done={(r['seed'],r['case']) for r in map(json.loads,p.open())}
    with p.open('a',buffering=1) as f:
        for seed in [7831049,2971351]:
            for name,extra in [('locked reference',{}),('1fs iid envelope timing',dict(fiber_timing_jitter_fs=1.)),
                ('0.25fs/read timing diffusion',dict(fiber_timing_step_fs=.25)),('1fs/read timing diffusion',dict(fiber_timing_step_fs=1.)),
                ('0.004rad/read carrier diffusion',dict(fiber_phase_step_rad=.004)),('0.015rad/read carrier diffusion',dict(fiber_phase_step_rad=.015)),
                ('timing and carrier diffusion',dict(fiber_timing_step_fs=.25,fiber_phase_step_rad=.01)),
                ('limited-memory stabilization',dict(fiber_timing_step_fs=1.,fiber_phase_step_rad=.015,fiber_drift_memory=.94))]:
                if (seed,name) in done:continue
                c={**BASE,'reads':512,'record_window':64,'brightness':180000.,'gain':28.5,**extra}
                r=replay(c,seed,512,1,factory=LoadedTaper);f.write(json.dumps(dict(case=name,seed=seed,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
