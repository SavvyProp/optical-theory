"""Fresh matrices on every issue and amplifier state retained between issues."""
import numpy as np
from loaded_test import r,l,fb,device,proj
def run():
    rows=[]
    amps=[[device(.5),device(.5)] for _ in range(2)]
    noises=[np.random.default_rng(1991) for _ in range(2)]
    for tick in range(6):
        seed=991337+tick
        ws,x=l.inputs(np.random.default_rng(seed),1)
        if tick%2==0:x=x.real*np.sqrt(2)
        x=x.T
        truth=l.to_time(x@ws[0].T@ws[1].T,l.NS)
        plans=r.fields(ws,x,'rotation',9)
        for i,mode in enumerate(['native-only','extended-idler']):
            y=l.to_time(x,l.NS)
            stages=[]
            for j,(pair,w) in enumerate(zip(plans,ws)):
                p=pair[i]
                target=fb.native(y)@w.T
                pre=fb.preamp(p,y,'depleted',r.BW)
                clean,y,draw=fb.receiver(pre,amps[i][j],noises[i],r.BW,True)
                wp=r.energy(p)
                rp=(np.arcsin(np.sqrt(l.ETA))/(l.COUPLING*np.sqrt(l.SLOPE)))**2*l.PUMP_PHOTON_FJ/1000
                stages.append(dict(weight_optical_pJ_vector=wp,reference_optical_pJ_vector=rp,amplifier_wall_pJ_vector=np.mean(draw),
                    partial_electrical_fJ_MAC=1000*((wp+rp)/.25+np.mean(draw))/r.N**2,
                    preamp_gain_dB=(20*np.log10(abs(proj(pre,target)))).tolist(),loaded_gain_dB=(20*np.log10(abs(proj(clean,target)))).tolist(),
                    output_mean_native_photons=l.BRIGHT*np.mean(abs(fb.native(y))**2)))
            rows.append(dict(**r.common(1,seed,mode),model='fresh matrix stream with carried amplifier state, frozen +0.5 dB bias per stage, depleted isolated propagation and ASE',stream_index=tick,
                input_kind='signed real' if tick%2==0 else 'complex IQ',stages=stages,steps=9,
                two_stage_full_rms=l.rel(y,truth),two_stage_native_rms=l.rel(fb.native(y),fb.native(truth)),
                two_stage_abs_error_squared=float(np.linalg.norm(y-truth)**2/l.NS),two_stage_target_norm_squared=float(np.linalg.norm(truth)**2/l.NS)))
    r.save(rows)
if __name__=='__main__':run()
