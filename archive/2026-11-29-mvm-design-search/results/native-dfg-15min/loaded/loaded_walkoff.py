"""Depleted, retimed traveling high-pump walkoff; native signal and idler co-moving.

Each sub-step translates the high-pump envelope on a zero-padded finite grid.
A spectral phase ramp centers the phase-matched pump carrier on tooth 63. The pump ring retimes its output
passively. Nominal source pre-emphasis assumes ideal periodic sinc response.
"""
import datetime,itertools,json,sys,time
import numpy as np
import study
from study import HERE,N,LIB,evaluate,logrow
Base=study.Stage
class WalkStage(Base):
    def set_program(self,w):
        super().set_program(w)
        if not self.final:return
        q=np.arange(2*N-1);h=np.sinc((q-(N-1))*.025*self.walk)
        inverse=1/h
        p=np.fft.fft(self.fields[:,:,:self.ns],axis=-1)/self.ns
        corrected=np.fft.ifft((p[:,:,:len(q)]*inverse),n=self.ns)*self.ns
        self.fields=np.concatenate([corrected,corrected[:,:,:self.ext]],axis=-1)
    def __init__(self,*args,**kwargs):
        self.final=False
        super().__init__(*args,**kwargs)
        # Base compiler has already found the effective time-domain masks.
        q=np.arange(2*N-1)
        c=np.sinc((q-(N-1))*.025*self.walk)
        p=np.fft.fft(self.fields[:,:,:self.ns],axis=-1)/self.ns
        corrected=np.fft.ifft(p[:,:,:len(q)]/c,n=self.ns)*self.ns
        self.fields=np.concatenate([corrected,corrected[:,:,:self.ext]],axis=-1)
        self.final=True;self.cache={}
    def translate(self,p,dt):
        if not dt:return p
        # Zero-pad before shifting through the envelope edge. The carrier
        # frequencies in the analytic pulse are positive tooth indices.
        length=p.shape[-1]
        pad=16; count=length+2*pad
        if dt not in self.cache:
            freq=np.fft.fftfreq(count,d=40/self.ns)-(N-1)*.025
            self.cache[dt]=np.exp(-2j*np.pi*freq*dt)
        return np.fft.ifft(np.fft.fft(np.pad(p,((0,0),(pad,pad))),axis=-1)*self.cache[dt],axis=-1)[:,pad:pad+length].copy()
    def three_wave_mix(self,s,i,p):
        if not self.walk:
            LIB.propagate(s.size,s,i,p,self.steps)
            return
        m=self.slices
        # Single centered guide expansion, with a physical zero-field border.
        # Packets walk off only inside the guide; crop once on re-capture.
        pad=max(8,int(np.ceil(abs(self.walk)*self.ns/40))+8)
        shape=[(0,0),(pad,pad)]
        S=np.pad(s/m,shape);I=np.pad(i/m,shape);P=np.pad(p/m,shape)
        P=self.translate(P,-self.walk/2)
        for j in range(m):
            P=self.translate(P,self.walk/(2*m) if j==0 else self.walk/m)
            LIB.propagate(S.size,S,I,P,1)
        P=self.translate(P,-self.walk*(m-1)/(2*m))
        s[:]=S[:,pad:-pad]*m;i[:]=I[:,pad:-pad]*m;p[:]=P[:,pad:-pad]*m
study.Stage=WalkStage
stop=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
if __name__=='__main__':
 lane=int(sys.argv[1])
 for walk in ([.2,.4,.6],[.3,.5,.55])[lane]:
  for seed,m in [(101,4),(36117,4),(101,8)]:
   if time.time()>=stop:quit()
   WalkStage.walk=walk;WalkStage.slices=m
   start=time.time()
   r=evaluate(4,29.,130000,.032,seed,10,2,8,.989,.8,8,4,.10,1088.,1,1.,40.,.10,1,.01,24,.2,40.,.05)
   r.update(walkoff_ps=walk,slices=m,elapsed_s=time.time()-start,finished_unix=time.time());logrow(r,f'loaded-walkoff-{lane}.jsonl')
   print(walk,m,seed,r['pair_rms'],r['wall_fj_mac'],flush=True)
