"""Parallel independent vectors occupy multiple time slots of each physical register.

The slowly moving programme is held for B independent pulses at each encounter.
Independent residual pumps for these B slots are paid for at start of residence.
For each native output rail one SOA sees the whole burst, with common inversion
and inter-packet depletion; the finite output filter also spans the whole burst.
"""
from dataclasses import asdict,replace
import json,math
import numpy as np
from ring import Ring,replay
from weak import HPJ

class PackedRing(Ring):
    def __init__(self,c,seed):
        super().__init__(c,seed)
        self.burst=b=c.pack_vectors
        if b<=1 or c.soa_group!=1:
            raise ValueError('PackedRing requires a multi-vector burst and one SOA on each native rail')
        self.sep=int(round(c.slot_ps/b/self.T*self.fs))
        self.spacing=self.sep*self.T/self.fs
        if abs(self.spacing-c.slot_ps/b)>.12:
            raise ValueError('sample resolution cannot represent the burst spacing accurately')
        self.centers=self.fs+np.arange(b)*self.sep
        self.ns=3*self.fs+(b-1)*self.sep
        self.recovery=np.array([.35**(self.spacing/1200)]*(b-1)+[.35**((self.issue_ns*1000-(b-1)*self.spacing)/1200)])
        f=np.fft.fftfreq(self.ns,1/self.fs)
        self.long_filter=np.sin(np.pi/2*np.clip((self.mid+c.terminal_pad+c.terminal_roll-np.abs(f-self.mid))/c.terminal_roll,0,1))
        self.filter_modes=np.sum(abs(self.long_filter)**2)/(self.ns/self.fs)
    def amplify(self,pre,state,rng):
        c=self.c;b=self.burst;m=self.m;fs=self.fs
        v=len(pre)//b
        if len(pre)!=v*b:raise ValueError('Each independent trajectory must contain all pulse slots')
        x=pre.reshape(v,b,m,-1)
        common=state.reshape(v,b,m)[:,0].copy()
        cap=math.log(10)*min(c.cap_db,c.gain_db+c.trim_db)/10
        frame=np.zeros((v,m,self.ns),complex)
        gain=np.broadcast_to(np.exp(common)[...,None],frame.shape).copy()
        work=ase=0.
        for j,start in enumerate(self.centers):
            field=x[:,j,:,self.sl]
            en=abs(field)**2*c.bright*HPJ/fs;acc=np.cumsum(en,axis=-1)
            if np.nanmax(acc/c.sat_pj)>100:return None,None,None,None,None
            G=np.exp(common)[...,None]
            emitted=c.sat_pj*np.log1p(G*np.expm1(acc/c.sat_pj))
            eff=np.maximum(1.,np.divide(np.diff(emitted,axis=-1,prepend=0.),en,out=np.broadcast_to(G,en.shape).copy(),where=en>1e-16))
            delta=emitted[...,-1]-acc[...,-1]
            frame[...,start:start+fs]=field*np.sqrt(eff);gain[...,start:start+fs]=eff
            common=cap+(common-delta/c.sat_pj-cap)*self.recovery[j]
            end=self.centers[j+1] if j<b-1 else self.ns
            gain[...,start+fs:end]=np.exp(common)[...,None]
            work+=np.mean(np.sum(delta,axis=1))/(b*.121)
            ase+=HPJ*c.nsp*self.filter_modes*np.mean(np.sum(np.mean(eff-1,axis=-1),axis=1))/(b*.121)
        clean=self.advance(frame,self.long_filter);noisy=clean
        if c.noise:
            nsp=c.nsp-.5 if c.vacuum else c.nsp
            z=(rng.normal(size=gain.shape)+1j*rng.normal(size=gain.shape))*np.sqrt(fs*nsp*np.maximum(0.,gain-1)/(2*c.bright))
            noisy=clean+self.advance(z,self.long_filter)
        def split(field):
            return np.stack([field[...,start-fs:start+2*fs] for start in self.centers],axis=1).reshape(pre.shape)
        state=np.repeat(common[:,None],b,axis=1).reshape(state.shape)
        return split(noisy),split(clean),state,work,ase

def packed_replay(c,seed,calls,streams,kind='dense'):
    b=c.pack_vectors;R=c.reads
    if calls%b or (R>1 and R%b):
        raise ValueError('Use complete B-slot optical batches for both residence and replay')
    effective=replace(c,reads=max(1,R//b))
    r=replay(effective,seed,calls//b,streams*b,kind,PackedRing)
    r.update(config=asdict(c),calls=calls,streams=streams,resident_reads_per_pump_copy=effective.reads,
             independent_pump_slots=b,average_vectors_per_batch=b,burst_spacing_ps=c.slot_ps/b)
    return r

if __name__=='__main__':
    from fixed import reference
    from weak import HERE
    test=[]
    for dim in [(2,32,4),(2,64,4),(4,64,8)]:
        for b,slot in [(1,140.),(1,200.),(2,200.),(3,300.),(4,400.),(6,600.)]:
            test.append(reference(*dim,pack_vectors=b,slot_ps=slot,walk_ps=0.,slices=1))
    with (HERE/'packed-pilot.jsonl').open('w',buffering=1) as fp:
        for c in test:
            r=(packed_replay if c.pack_vectors>1 else replay)(c,51781,12,1)
            fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            print(c.modes*c.teeth,c.pack_vectors,[(round(q['fj_mac'],2),round(q['full_rms'],3),round(q['min_local_gain_db'],3)) for q in r.get('stages',[])],flush=True)
