"""One switched, saturating idler amplifier encounter halfway through accumulation."""
import math
import numpy as np
from weak import HPJ

class Midstage:
    def __init__(self,ring):
        self.r=ring;c=ring.c
        self.cap=c.mid_gain_db*math.log(10)/10
        self.insertion=10**(-(c.mid_insert_db-c.mid_bypass_db)/20)
        if self.insertion>1.:raise ValueError('Midstage insert loss cannot be less than bypass loss')
        self.field_factor=math.exp(.5*self.cap)*self.insertion
        self.state=None
        # Keep the full first-order idler beat span [-K+1, 2K-2] and guard
        # wings. A physical band filter is charged with each amplifier site.
        freq=abs(ring.f-ring.mid);limit=1.5*(ring.k-1)+2.5
        self.band=np.sin(np.pi/2*np.clip((limit+3.-freq)/3.,0.,1.))
        self.modes=float(np.sum(self.band**2)/3)
    def apply(self,branches,rng,training):
        r=self.r;c=r.c;p=r.p;fs=r.fs
        if r.bus_i:
            avg=branches.mean(axis=2,keepdims=True)
            dark=branches-avg
            field=avg*math.sqrt(p)
        else:
            dark=None;field=branches
        x=field*self.insertion
        if c.vacuum and not training:
            width=r.norm*math.sqrt(max(0,1-self.insertion**2)*fs/(4*c.bright))
            x=x+width*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
        st=np.full(x.shape[:-1],self.cap) if self.state is None or training else self.state
        gain=np.exp(st)[...,None]
        en=abs(x/r.norm)**2*c.bright*HPJ/fs
        acc=np.cumsum(en,axis=-1);normalized=acc/c.sat_pj
        if not np.isfinite(normalized).all() or np.max(normalized)>100:raise ValueError('Intermediate SOA leaves dynamic range')
        energy=c.sat_pj*np.log1p(gain*np.expm1(normalized))
        eff=np.maximum(1.,np.divide(np.diff(energy,axis=-1,prepend=0.),en,out=np.broadcast_to(gain,en.shape).copy(),where=en>1e-18))
        delta=energy[...,-1]-acc[...,-1]
        if not training:self.state=self.cap+(st-delta/c.sat_pj-self.cap)*.35**(r.issue_ns/1.2)
        raw=x*np.sqrt(eff)
        if c.noise and not training:
            nsp=c.mid_nsp-.5 if c.vacuum else c.mid_nsp
            width=r.norm*np.sqrt(fs*nsp*(eff-1)/(2*c.bright))
            raw=raw+width*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
        out=r.advance(raw,self.band)
        # The binary-tree dark modes leave the physical amplifier through the
        # unused splitter inputs. They contain only the associated vacuum.
        if dark is not None:out=out/math.sqrt(p)+dark
        work=float(np.mean(np.sum(delta,axis=(1,2)))/.121)
        ase=float(HPJ*c.mid_nsp*self.modes*np.mean(np.sum(np.mean(eff[...,r.sl]-1,axis=-1),axis=(1,2)))/.121)
        return out,work,ase

if __name__=='__main__':
    from fixed import reference,run
    from weak import HERE
    todo=[]
    for m,k,p in [(2,32,2),(2,64,2),(4,64,4),(2,128,4),(8,64,8)]:
        for loss in ('low','medium'):
            for bus in ('none','idler'):
                for db in (0.,3.,6.,9.):
                    c=reference(m,k,p,loss=loss,common_bus=bus,tree_layer_db=.02,mid_gain_db=db,
                              slot_ps=160.,gain_db=26.4,trim_db=.3,walk_ps=0.,slices=1,samples_per_tooth=4,min_samples=48)
                    todo.append((f'{m}x{k}-p{p}-{loss}-{bus}-{db:g}dB',c))
    run(todo,HERE/'midgain-pilot.jsonl',6,1,78173)
