"""Interleaved high-pump return, loaded propagation and native pumped output on the same circular optical clock."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
import argparse
import json
import math
import numpy as np
from stationary_edge import HERE, RestoredBank, OPA, setup, native_basis, pair_code, make_w
from shared_clock import Shared,rotate

class PhysicalClock(Shared):
    def core_return(self,fields,rng,quantum):
        op=self.op;c=op.c;step=c['issue_ps']/self.clock;J=c['nr_streams'];V=op.passes
        schedule=[]
        for k in range(len(fields)):
            ts=k*step+.25/J;turn=math.floor(ts);center=round((ts-turn)*self.Q)%self.Q;schedule.append((turn,center))
        sample_slot=self.clock/J/self.T
        capture=(op.u>=.5-sample_slot/2)&(op.u<.5+sample_slot/2)
        s=np.zeros((1,op.sites,self.Q),complex);i=np.zeros_like(s)
        raw=[None]*len(fields);X=[op.ingress(z) for z in fields]
        last=schedule[-1][0]+V;er=10**(-c['reset_db']/10);mean=op.mean_return
        memory=[None]*V;feed_energy=np.zeros(len(fields));high_spread=[]
        for lap in range(last+1):
            high=np.zeros_like(s);active=[]
            for k,(turn,center) in enumerate(schedule):
                t=lap-turn
                if t==V:
                    G=self.pulse(center,0.,1.+op.span_delay+1/op.walk_den);G=np.sqrt(er+(1-er)*G**2)
                    read=(np.sqrt(1-op.terminal_eps**2)*i+op.terminal_eps*op.terminal_phase[None,:,None]*s)*G
                    if np.any(op.out_align):read=rotate(read,self.align)
                    read=np.einsum('hq,vhqt->vht',op.star_phase,op.bankview(read))*op.port/(op.norm*np.sqrt(op.m))
                    raw[k]=self.get(read,center);bar=np.sqrt(np.maximum(er,1-G**2));s*=bar;i*=bar
            for k,(turn,center) in enumerate(schedule):
                t=lap-turn
                if t==0:
                    G=self.pulse(center,-op.span_delay,1.);bar=np.sqrt(np.maximum(er,1-G**2));s*=bar;i*=bar
                    if quantum:
                        noise=op.norm*np.sqrt(op.FS/(2*op.bright))*(rng.normal(size=X[k].shape)+1j*rng.normal(size=X[k].shape))
                        X[k]=X[k]+noise*capture[None,None,:]
                    s+=self.array(X[k],center)
                if 0<=t<V:
                    template=op.pumps[t][None]
                    if memory[t] is None:base=template;packet=template
                    else:
                        pred=mean[t]*capture;back=memory[t]
                        if op.fiber_GDD or c.get('lock_return_phase'):
                            pred=op_shift(pred,op.static_fiber_h);back=op_shift(back,op.static_fiber_h)
                        base=template-op.ramp*pred;phi=rng.normal(0,c['ret_phase'],(*back.shape[:-1],1)) if quantum else 0.
                        packet=op.ramp*np.exp(1j*phi)*back+base
                    feed_energy[k]+=np.sum(abs(base/op.ret_in)**2)/op.FS/(.25*op.slope)
                    high+=self.array(packet,center);active.append((t,center))
            if lap<last:
                s,i=self.propagate(s,i,high)
                assigned=np.zeros(self.Q,bool)
                for t,center in active:
                    memory[t]=self.get(high,center)*capture
                    assigned|=self.array(capture.astype(float),center)>0
                den=np.sum(abs(high)**2)
                if den>0:high_spread.append(np.sum(abs(high[...,~assigned])**2)/den)
        return raw,feed_energy,float(max(high_spread,default=0))
def op_shift(z,H):
    return np.fft.ifft(np.fft.fft(z,axis=-1)*H,axis=-1)

def run(seed,calls,kind,setting):
    doc=json.loads((HERE/setting).read_text());q=doc['setting'] if 'setting' in doc else doc['cases']['0'];h,L,F,g,pitch=q['site'];d=q['d'];n=h*d
    c,geo=setup(h,L,F,g,pitch,'locked',opts=q['opts'])
    B,_=native_basis(SimpleNamespace(k=F,T=1000/pitch,hermitian=True,logical_to_teeth=pair_code(F,'flat')),d,q['edge'])
    mat=np.kron(np.eye(h),B);o=replace(OPA(**q['o']),fit_depletion=q['o']['fit_depletion']*d/F)
    noisy=kind=='noisy';c.update(noise=noisy,source_vacuum=noisy)
    weights=np.random.default_rng(seed+14333);data=np.random.default_rng(seed+35597);rng=np.random.default_rng(seed+9833)
    truth=data.uniform(-np.sqrt(3),np.sqrt(3),(calls,n));fields=None;layers=[]
    for j in range(2):
        W=make_w(weights,n,'dense');physical=mat@W@mat.T
        off=dict(c,noise=False,source_vacuum=False)
        cal=RestoredBank(off,physical,seed+857*j,o=o,ch=None);rr=np.random.default_rng(seed+7723+j)
        if q['fit']:
            X=rr.uniform(-np.sqrt(3),np.sqrt(3),(q['fit'],n));ref=cal.encode((X@W.T)@mat.T);y=cal.encode(X@mat.T)
            y=cal.flow(y,None,None,rr,True)[0]
            for _ in range(5):_,clean,*_=cal.amplifier(y,None,rr)
            cf=np.sum((ref*clean.conj()).real,axis=(0,2))/np.sum(abs(clean)**2,axis=(0,2))
            physical*=np.repeat(np.clip(cf,.7,1.3)*10**(.16/20),F)[:,None]
        sim=RestoredBank(c,physical,seed+857*j,o=o,ch=None)
        train=sim.encode(data.uniform(-np.sqrt(3),np.sqrt(3),(4,n))@mat.T)
        _,sim.mean_return,_=sim.flow(train,None,None,rng,True);sim.lock_external_return(sim.mean_return)
        if fields is None:fields=[sim.encode(truth[k:k+1]@mat.T) for k in range(calls)]
        local=[sim.encode(((sim.decode(x)@mat).conj()@W.T)@mat.T) for x in fields]
        clock=PhysicalClock(sim);raw,energy,spread=clock.core_return(fields,rng,noisy)
        truth=truth@W.T;ref=sim.encode(truth@mat.T);fields=[];gains=[]
        for b,x in enumerate(raw):
            y,clean,*_=sim.amplifier(x,None,rng);fields.append(y)
            gains.append(20*np.log10(abs(np.vdot(local[b],clean))/np.vdot(local[b],local[b]).real))
        field=np.concatenate(fields);diff=field-ref
        layers.append(dict(full_rms=np.linalg.norm(diff)/np.linalg.norm(ref),native_rms=np.linalg.norm(diff[...,sim.sl])/np.linalg.norm(ref),
             minimum_local_gain_db=min(gains),source_fill_pj=energy[0],mean_hot_weight_pj=energy[1:].mean(),
             max_return_energy_outside_all_active_slots=spread,actual_estimated_weight_pj_R96=(energy[0]+95*energy[1:].mean())/96,
             restorer_pj=sim.gain_cell.ledger[-1]['restorer_wall_pj'],actual_switch_gate_pj=(geo['sum_gate_on_ps_per_vector']+2*c['restorer_read_margin_ps']*h)/50))
        st=layers[-1];st['including_1V_gates_fj']=1000*(st['actual_estimated_weight_pj_R96']+st['restorer_pj']+st['actual_switch_gate_pj'])/n**2
    return dict(n=n,mode=kind,full_shared_clock_ps=c['clock_ps'],clock_samples=clock.Q,physical_streams=c['nr_streams'],issue_ps=c['issue_ps'],
                observations=calls,stages=layers,scope='Complete shared signal/idler/pump time arrays, carried pump in its assigned external slot, shot noise and output OPA. Per-lap random low-port phase drift omitted in this shared-clock interaction.')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='coded-clock');ap.add_argument('--calls',default=16,type=int);ap.add_argument('--seeds',nargs='+',type=int,default=[735301]);ap.add_argument('--modes',nargs='+',default=['clean','noisy'])
    ap.add_argument('--setting',default='pilot-stationary-edge-settings.json');a=ap.parse_args();out=HERE/(a.name+'.jsonl');seen={tuple(z['id']) for z in map(json.loads,out.open())} if out.exists() else set()
    for seed,mode in product(a.seeds,a.modes):
        key=(seed,mode,a.calls)
        if key in seen:continue
        row=dict(id=key)
        try:row['result']=run(seed,a.calls,mode,a.setting);json.dumps(row,allow_nan=False)
        except (ValueError,ArithmeticError) as exc:row['failure']=str(exc)
        with out.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
