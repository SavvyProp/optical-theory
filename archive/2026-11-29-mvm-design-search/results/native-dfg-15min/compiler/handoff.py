"""Both stages carry the actual in-window broadband field through native filters.

Isolated 40 ps bursts, finite two-switch branch registers, smooth flat-group-delay
band selectors, stateful saturated SOAs. Sidebands inside each accepted packet
are passed to the next DFG stage. Light outside the native clock window is
discarded at a packet gate and its energy is recorded. No fabricated filter
response, dispersive group delay, continuous inter-packet ASE or control-power
estimate is implied. Compile each fixed setting against the selected native bins.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from matched import cfg
from study import N, Stage, PHOTON_PJ, SOA, calibration_gain, energy, fieldgain


def window(stage,b,y,mode):
    shift=b*40/stage.B
    if not shift:return y
    t=(np.arange(stage.ns)+.5)*40/stage.ns
    # Positive spectral phase is a cyclic advance. The complementary path
    # switch in both arms wraps the first shift ps to the end of the output.
    phi=(t-shift)%40
    lo=np.arctan(.01)
    swing=np.pi/2-2*lo
    a=lo+swing*ndtr((t-shift)*2.5631/1.5)
    b=lo+swing*ndtr((phi-(40-shift))*2.5631/1.5)
    gate=np.where(t<shift,np.cos(a)*np.sin(b),np.sin(a)*np.cos(b))
    return y*gate*10**(-.06/20)


class OpticalStage(Stage):
    def branch_window(self,b,y,mode):
        y=window(self,b,y,mode)
        offset=int(self.orders[b,-1]*self.up)
        if b==0:self.wave=np.zeros_like(y)
        self.wave+=np.roll(y,-offset,axis=1)*self.amp/(np.sqrt(self.B)*self.norm)
        return y


def amplify(y,amp,rng):
    ns=y.shape[1]
    en=abs(y)**2*amp.pb*PHOTON_PJ/ns
    acc=np.cumsum(en,axis=1)
    g=np.exp(amp.state[:,None])
    out=np.log1p(g*np.expm1(acc/amp.sat))*amp.sat
    delta=np.diff(out,axis=1,prepend=0)
    gi=np.maximum(1.,np.divide(delta,en,out=np.broadcast_to(g,en.shape).copy(),where=en>1e-20))
    wall=float(np.mean(out[:,-1]-acc[:,-1])/SOA)
    amp.state=amp.available+(amp.state-(out[:,-1]-acc[:,-1])/amp.sat-amp.available)*amp.rho
    noise=(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))*np.sqrt(ns*amp.nsp*(gi-1)/(2*amp.pb))
    return y*np.sqrt(gi),noise,wall


def select(wave,padding,frames=12):
    ns=wave.shape[1]; start=ns*4
    arr=np.zeros((len(wave),frames*ns),complex)
    arr[:,start:start+ns]=wave
    f=np.fft.fftfreq(frames*ns,1/ns)
    roll=2.
    p=np.clip(np.minimum((f+.5+padding)/roll+.5,(N-.5+padding-f)/roll+.5),0,1)
    response=.5-.5*np.cos(np.pi*p)
    y=np.fft.ifft(np.fft.fft(arr)*response)
    return y[:,start:start+ns],np.clip(1-energy(y[:,start:start+ns])/energy(y),0,1)


def simulate(seed,pad,edge,calls=24,reset=0,margin=.16,lap_extra=.2,step_count=4,up=8,gain_db=29.):
    rg=np.random.default_rng(np.random.SeedSequence([seed,N]))
    ws=rg.normal(size=(2,N,N));ws/=np.linalg.norm(ws,axis=-1,keepdims=True)
    if edge:
        # Mix two native edge coordinates through two full-rank orthogonal permutations.
        ws[0]=np.roll(np.eye(N),1,axis=0);ws[1]=np.roll(np.eye(N),-1,axis=0)
    x=rg.uniform(-np.sqrt(3),np.sqrt(3),(calls,3,N))
    if edge:x[:,:,1:-1]=0.
    tr=np.random.default_rng(seed+722); vs=np.random.default_rng(seed+9811);nr=np.random.default_rng(seed+459)
    st=[];amps=[]
    for w in ws:
        s=OpticalStage(w,4,gain_db,180000,.032,1200,up,1.08,.80,8,step_count,output_db=1.,isolation_db=40.,
            bleed_phase=.1,return_jitter=.01,lap_extra_db=lap_extra,facet_isolation_db=40.,facet_drift=.03)
        s.flow(tr.uniform(-np.sqrt(3),np.sqrt(3),(10,N)),'train')
        val=tr.uniform(-np.sqrt(3),np.sqrt(3),(4,3,N))
        pre=np.array([s.flow(v,'load') for v in val]);s.store.clear()
        bias,_,factory=calibration_gain(N,s.gain,s.br,30.,30.,.35,3.01,pre,val@w.T,.03)
        amps.append(factory(bias+(margin[len(st)] if isinstance(margin,tuple) else margin)));st.append(s)
    target=[];err=[];whole=[];cost=[[],[]];tails=[[],[]];gains=[[],[]];oob=[[],[]]
    first_target_energy = first_native_error = first_sideband_energy = 0.
    for call,xin in enumerate(x):
        z=xin
        wish=xin@ws[0].T@ws[1].T
        for j,(s,a) in enumerate(zip(st,amps)):
            if reset and call%reset==0:s.store.clear()
            wanted=z[:,:N].conj()@ws[j].T
            s.flow(z,'load',vs)
            clean,noise,wall=amplify(s.wave,a,nr)
            cf,_=select(clean,pad)
            yn,tail=select(clean+noise,pad)
            z=np.fft.fft(yn)/s.ns
            if j == 0:
                first_target_energy += energy(wanted)
                first_native_error += energy(z[:, :N] - wanted)
                first_sideband_energy += energy(z[:, N:])
            zc=np.fft.fft(cf)/s.ns
            gains[j].extend(fieldgain(zc[:,:N],wanted))
            cost[j].append((s.lastcost+wall)*1000/N**2);tails[j].append(tail)
            oob[j].append(energy(z[:,N:])/energy(z))
        target.append(energy(wish));err.append(energy(z[:,:N]-wish))
        whole.append(err[-1]+energy(z[:,N:]))
    return dict(seed=seed,gain_db=gain_db,calls=calls,reset=reset,margin_db=margin,lap_extra_db=lap_extra,up=up,rk_steps=step_count,edge_pair=edge,extra_passband_teeth_each_side=pad,
            first_stage_native_rms=math.sqrt(first_native_error / first_target_energy),
            first_stage_full_packet_rms=math.sqrt((first_native_error + first_sideband_energy) / first_target_energy),
            pair_native_rms=float(np.sqrt(sum(err)/sum(target))),
            pair_full_packet_rms=float(np.sqrt(sum(whole)/sum(target))),
            core_fj_mac=[float(np.mean(v)) for v in cost],
            min_projected_gain_db=[float(min(v)) for v in gains],
            postfilter_outside_native_power=[float(np.mean(v)) for v in oob],
            postfilter_outside_gate_power=[float(np.mean(v)) for v in tails])

if __name__=='__main__':
    with Path(__file__).with_suffix('.jsonl').open('w') as f:
        for edge in (False,True):
            for pad in (0.,2.,4.,8.):
                for seed in (101,36117):
                    f.write(json.dumps(simulate(seed,pad,edge),allow_nan=False)+'\n');f.flush()
