"""Silicon-router insertion, untracked inter-order tilt and post-calibration drift on real input fields."""
import datetime,json
import numpy as np
from tile_packet import HERE,Tile,Router
from iq_pair import replay
from temporal_twin import TemporalTwin
from independent_holdouts import specs

class DriftTemporal(TemporalTwin):
    def __init__(self,c,w,dev):
        self.deployed=False;super().__init__(c,w,dev);rng=np.random.default_rng(dev+521407);old=self.awgr
        phase=np.array(old.arm_phase)+rng.normal(0,c.get('hot_phase_rad',0.),self.m)
        delay=np.array(old.arm_delay_error_periods)+rng.normal(0,c.get('hot_delay_fs',0.)*c['pitch']*1e-6,self.m)
        self.awgr=Router(self.m,1,old.loss_db+c.get('hot_extra_db',0.),tuple(phase),tuple(delay));self.deployed=True
        F=self.fs;sl=np.fft.fftfreq(3*F)*F;a=self.offsets[:,None]+sl[None,:];tau=1/max(1,self.fmax);edge=10**(-c.get('hot_full_aperture_edge_db',0.)/20)
        # A real causal two-tap field response. Native middle = 0dB and both
        # extremes receive the requested added insertion. Its true ripple and
        # phase stay in the finite field. T/fmax extra delay is physically positive.
        self.coverage=(1+edge)/2+(1-edge)/2*np.exp(-2j*np.pi*(a-self.fmax/2)*tau)

    def image_ingress(self,raw):
        if self.deployed:
            F=self.fs;z=np.zeros((*raw.shape[:-1],3*F),complex);z[:,:,F:2*F]=raw
            raw=np.fft.ifft(np.fft.fft(z,axis=-1)*self.coverage,axis=-1)[:,:,F:2*F]
        return Tile.input(self,raw)

def main():
    _,base,_,geo,_=next(x for x in specs() if x[0]=='time128-resident');p=HERE/'AWGR-order-drift.jsonl';done=set()
    if p.exists():done={r['case'] for r in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for label,initial,xt,static,phase,delay,loss,edge in [('reference-200GHz-IL',1.8,-13.,0,0,0,0,0),('calibrated-fabric',2.7,-10.,20.,0,0,0,0),('moderate-untracked',1.8,-13.,0.,.03,5.,.2,.5),('high-order-stress',2.7,-10.,20.,.10,25.,.3,1.5)]:
            if label in done:continue
            c={**base,'awgr_db':initial,'awgr_xt_db':xt,'spatial_jitter_fs':static,'hot_phase_rad':phase,'hot_delay_fs':delay,'hot_extra_db':loss,'hot_full_aperture_edge_db':edge,'record_source_ledger':True,'device_seed':421333}
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,51187345,48,factory=DriftTemporal)
                json.dumps(r,allow_nan=False)
            except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=label,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geo,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
