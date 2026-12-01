"""Coissued native packets and a single physical delay per directional pump bus.

The previous guide output is delayed by one true vector-issue period, even
when that period is not an integer number of roundtrips. The fiber returns
the complete broadband field in real time, including leakage into the next
slot and the dark-clear cycle. The ingress pump replaces expected depletion.
"""
from pathlib import Path
from collections import deque
import json,math,argparse,datetime
import numpy as np
from shared_clock import Shared,rotate,NativeBanks,StationaryMaterial,ModalCoupon,make_w
HERE=Path(__file__).resolve().parent

class PumpStream(Shared):
    def delayed(self,history,lag,frac,zero):
        if not frac:return history[-lag] if len(history)>=lag else zero
        prev=history[-lag] if len(history)>=lag else zero
        prev2=history[-lag-1] if len(history)>lag else zero
        return np.concatenate([prev2[...,-frac:],prev[...,:-frac]],axis=-1)

    def transport(self,fields,rng,noise=True,reuse=True):
        op=self.op;c=op.c;Q=self.Q;step=c['issue_ps']/self.clock;D=round(step*Q);lag,frac=divmod(D,Q)
        if lag<2 or abs(D-step*Q)>1e-6:raise ValueError('A sampled causal fiber requires a two-clock buffer and an integral sample delay.')
        if c.get('pump_tap',1.)!=1.:raise ValueError('The physical delay is connected directly to its external resident data bus.')
        J=c['nr_streams'];V=op.passes;off=round(.25*Q/J);events={};last=0
        for k in range(len(fields)):
            born,t0=divmod(k*D+off,Q)
            for t in range(V+1):events.setdefault(born+t,[]).append((k,t,t0))
            last=born+V
        phase=lambda sig:np.exp(1j*rng.normal(0,sig,(1,op.sites,1)))
        s=np.zeros((1,op.sites,Q),complex);i=np.zeros_like(s);zero=np.zeros_like(s)
        vac=lambda:op.norm*np.sqrt(op.FS/(2*op.bright))*(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))
        ref=op.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(4,op.n)))
        _,mean,_=op.flow(ref,None,None,rng,True);op.lock_external_return(mean)
        masks=op.pumps;refmean=np.stack(mean)
        if op.fiber_GDD or c.get('lock_return_phase'):
            refmean=np.fft.ifft(np.fft.fft(refmean,axis=-1)*op.static_fiber_h,axis=-1)
        top=masks-op.ramp*refmean;history=deque(maxlen=lag+3)
        # Filter complete adjacent high-port blocks before taking the central
        # clock. The reserved previous and following block cover the physical
        # fiber group-delay spread. A common phase lock is charged per bus.
        om=2*np.pi*c['pitch']/1000*(np.fft.fftfreq(3*Q)*op.FS-(op.f-1))
        H=np.exp(-.5j*op.fiber_GDD*om**2)
        window=np.ones(3*Q);edge=np.sin(.5*np.pi*(np.arange(Q//2)+.5)/(Q//2))**2;window[:Q//2]=edge;window[-Q//2:]=edge[::-1]
        if c.get('lock_return_phase'):
            phase0=np.ravel(np.asarray(op.static_fiber_h)[...,0])/np.exp(-.5j*op.fiber_GDD*op.weight_omega[0]**2);H=phase0[:,None]*H
        fiber_spread=abs(op.fiber_GDD)*np.ptp(om)
        if fiber_spread>self.clock/2:raise ValueError('Long dispersion requires a larger overlap-save fiber guard.')
        floors=10**(-c['reset_db']/10);out=[None]*len(fields);slope=op.slope;drive=0.;external=0.;target_power=0.;mismatch=0.
        cache={};X=[op.ingress(z) for z in fields]
        for now in range(last+1):
            slots=events.get(now,());pump=np.zeros_like(s);ideal=np.zeros_like(s)
            for k,t,n0 in slots:
                key=(n0,t==0)
                if key not in cache:
                    start=-op.span_delay if t==0 else 0.;end=1. if t==0 else 1.+op.span_delay+1/op.walk_den
                    cache[key]=self.pulse(n0,start,end)
                if t==V:
                    G=cache[key];pickup=np.sqrt(floors+(1-floors)*G**2)
                    read=(np.sqrt(1-op.terminal_eps**2)*i+op.terminal_eps*op.terminal_phase[None,:,None]*s)*pickup
                    if np.any(op.out_align):read=rotate(read,self.align)
                    raw=(np.einsum('hq,vhqt->vht',op.star_phase,op.bankview(read))*op.port/(op.norm*np.sqrt(op.m)))
                    out[k]=self.get(raw,n0);bar=np.sqrt(np.maximum(floors,1-pickup**2));s*=bar;i*=bar
            for k,t,n0 in slots:
                if t==0:
                    G=cache[n0,True];bar=np.sqrt(np.maximum(floors,1-G**2));s*=bar;i*=bar;s+=self.array(X[k],n0)
                    if noise:s+=G*vac()
                if t<V:
                    a=top[t] if k and reuse else masks[t];pump+=self.array(a[None],n0);ideal+=self.array(masks[t][None],n0)
            drive+=np.sum(abs(pump)**2)/op.FS/(.25*slope*(op.ret_in**2 if reuse else 1.))
            if reuse:
                if op.fiber_GDD or c.get('lock_return_phase'):
                    blocks=np.concatenate([self.delayed(history,lag+k,frac,zero) for k in (1,0,-1)],axis=-1)
                    returning=rotate(blocks*window,H)[:,:,Q:2*Q]*op.ramp
                else:returning=self.delayed(history,lag,frac,zero)*op.ramp
                if noise:returning*=phase(c['ret_phase'])
                pump+=returning;external+=np.sum(abs(returning)**2)
            if now<last:
                mismatch+=np.sum(abs(pump-ideal)**2);target_power+=np.sum(abs(ideal)**2)
                s,i,ph=self.propagate(s,i,pump,True);history.append(ph)
                if noise:
                    s*=phase(c['lap_phase']);i*=phase(c['lap_phase']);s+=np.sqrt(1-op.ds**2)*vac()
                    sigma=c['return_jitter_fs']*c['pitch']*1e-6;cf=c.get('common_timing_fraction',0.)
                    common=rng.normal(0,sigma*np.sqrt(cf),(1,op.sites,1));omega=-2j*np.pi*(self.freq-(op.f-1)/2)
                    drift=lambda:np.exp((common+rng.normal(0,sigma*np.sqrt(1-cf),(1,op.sites,1)))*omega)
                    s=rotate(s,drift());i=rotate(i,drift())
        state=np.full((1,op.h),min(c['gain_db']+c['trim_db'],c['cap_db'])*np.log(10)/10);ys=[];cleans=[];soa=ase=0.
        for field in out:
            y,clean,state,a,b,_=op.amplifier(field,state,rng);ys.append(y);cleans.append(clean);soa+=a;ase+=b
        return ys,cleans,dict(actual_vectors=len(fields),true_fiber_delay_ps=D/Q*self.clock,optical_samples_per_clock=Q,loop_integer_clocks=lag,loop_additional_samples=frac,
            physical_pump_fiber_m=getattr(op,'fiber_length_m',None),residual_fiber_GDD_ps2=op.fiber_GDD,nyquist_band_fiber_delay_spread_ps=float(fiber_spread),
            average_pump_electrical_pJ=drive/len(fields),average_output_SOA_electrical_pJ=soa/len(fields),average_ASE_electrical_pJ=ase/len(fields),
            physical_core_fJ_MAC=(drive+soa+ase)*1000/(len(fields)*op.n**2),returned_high_field_mismatch_RMS=float(np.sqrt(mismatch/target_power)),
            returned_high_energy_over_target=float(external/target_power))

def run(src,seed,count,noise,reuse):
    r=next(q for l in open(HERE/(src+'.jsonl')) if 'result' in (q:=json.loads(l)));c=dict(r['result']['config']);c.update(noise=noise,source_vacuum=noise);n=r['result']['n'];rg=np.random.default_rng(seed)
    W=[make_w(rg,n,'dense') for j in (0,1)];x=rg.uniform(-np.sqrt(3),np.sqrt(3),(count,n));fields=[];stats=[]
    for j in (0,1):
        op=StationaryMaterial(c,W[j],c['device_seed']+j,coupon=ModalCoupon(**r['coupon'])) if 'coupon' in r else NativeBanks(c,W[j],c['device_seed']+j)
        if not fields:fields=[op.encode(v[None]) for v in x]
        local=[op.encode(op.decode(v).conj()@W[j].T) for v in fields];x=x@W[j].T;gold=np.concatenate([op.encode(v[None]) for v in x]);sh=PumpStream(op);fields,clean,z=sh.transport(fields,rg,noise,reuse)
        y=np.concatenate(fields);local=np.concatenate(local);clean=np.concatenate(clean);sq=lambda v:np.sum(abs(v)**2,axis=(1,2));e=sq(y-gold);dn=sq(gold)
        gain=20*np.log10(abs(np.sum(clean*local.conj(),axis=(1,2)))/sq(local));z.update(full_RMS=float(np.sqrt(e.sum()/dn.sum())),max_vector_error=float(np.sqrt(np.max(e/dn))),minimum_gain_dB=float(gain.min()),median_gain_dB=float(np.median(gain)));stats.append(z)
    return dict(source=src,seed=seed,static_device_seed=c['device_seed'],N=n,actual_independent_vectors=count,temporal_streams=c['nr_streams'],clock_ps=c['clock_ps'],noise=noise,reuse=reuse,stage=stats,
        boundary='Single physical time-domain pump delay per directional guide, complete causal field. Fiber loss, dispersion and phase lock from the source row; 25% wall pump, incremental SOA/ASE. Stochastic attenuation and ASE per the archived semiclassical convention.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--sources',nargs='+',required=True);ap.add_argument('--name',required=True);ap.add_argument('--seeds',nargs='+',type=int,default=[799813]);ap.add_argument('--vectors',type=int,default=24);ap.add_argument('--clean',action='store_true');ap.add_argument('--direct',action='store_true');a=ap.parse_args();f=HERE/(a.name+'.jsonl')
    seen={tuple(v['index']) for l in f.open() for v in [json.loads(l)]} if f.exists() else set()
    for seed in a.seeds:
        for src in a.sources:
            key=(src,seed,a.vectors,a.clean,a.direct)
            if key in seen:continue
            try:r=run(src,seed,a.vectors,not a.clean,not a.direct)
            except (ValueError,ArithmeticError) as exc:r=dict(rejected=str(exc))
            r.update(index=key,UTC=datetime.datetime.now(datetime.timezone.utc).isoformat());f.open('a').write(json.dumps(r,separators=(',',':'))+'\n');print(src,[(s['full_RMS'],s['physical_core_fJ_MAC']) for s in r.get('stage',[])],flush=True)
