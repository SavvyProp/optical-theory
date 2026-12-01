"""Matched ablations on fixed physical devices and the same two native matrices.

The weak and noise-free controls isolate deterministic errors. They are not
entered in the loaded energy or precision frontier.
"""
from banked_star import config,replay,NativeBanks,make_w
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent


def main():
    cases={
      'nominal':{},'perfect-differential-timing':dict(return_jitter_fs=0.,lap_phase=0.),
      'low-phase-drift':dict(return_jitter_fs=1.,lap_phase=.002),
      'balanced-mode-pair':dict(facet_offset=.07,facet_jitter=.02),
      'stabilized-and-balanced':dict(return_jitter_fs=.8,lap_phase=.002,facet_offset=.07,facet_jitter=.02),
      'low-depletion-loop':dict(ret_phase=.001,return_db=.4),
      'gain-flat-control':dict(sat_pj=1e6),
      'no-added-noise-control':dict(source_vacuum=False,noise=False),
      'linear-control':dict(source_vacuum=False,noise=False,sat_pj=1e8,ret_phase=0.,return_jitter_fs=0.,lap_phase=0.,facet_jitter=0.,trim_db=0.,distributed=False,walk_ps=0.),
      'low-noise-standard-input':dict(gain_db=25.,trim_db=.22,sat_pj=60.),
      'higher-brightness-sensitivity':dict(bright=360000,sat_pj=120.,trim_db=.25),
      }
    rows=[];native=NativeBanks.one_mix
    for h,m,d in [(1,8,2),(2,8,1),(2,8,2)]:
        for label,changes in cases.items():
            c=config(h,m,2,25.,d,'uniform-walk');c.update(fit_steps=4,fit_terminal=True,band_order=4,band_pad=8.,trim_db=.25,gain_db=27.,sat_pj=50.,fs=4*m*m*d,device_seed=321)
            c.update(changes)
            if label=='linear-control':
                def thin(self,s,i,p):i+=p*s.conj()
                NativeBanks.one_mix=thin
            else:NativeBanks.one_mix=native
            q=replay(c,42017,5,2);q['diagnostic']=label;rows.append(q)
            print(h,m,d,label,[(round(float(s['reused_core_fj']),2),round(float(s['full_rms']),3),round(s['min_local_gain_db'],2)) for s in q['layers']],flush=True)
            (HERE/'walk-diagnostics.json').write_text(json.dumps(rows,allow_nan=False)+'\n')

if __name__=='__main__':main()
