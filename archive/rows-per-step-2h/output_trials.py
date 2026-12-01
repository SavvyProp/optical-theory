"""Independent finite-word weak-field stress and energy screening for rows per step."""
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse
import json
import math
import sys

import numpy as np

from output_optics import DOT, MACS, OutputSettings, T_PS, output_cost, output_preemphasis, reassemble
sys.path.insert(0,str(DOT/'section'))
from bus import U, F, WIDTH, RAILS

HERE=Path(__file__).resolve().parent


def fresh_probes(seed, calls=4, fs=512, walkoff=.12, input_vectors=None):
    """Eight WG dot segment spectra in the linear undepleted, flat-response limit.

    Each row has the wanted diagonal and all 262 unwanted difference teeth.
    Convolving the finite product with a 0.12-word walkoff preserves integrated
    row fields and mixes the beginning/end transients. Exact nonlinear QPM
    and signal/partial loading are reserved for the separate full-system replay.
    """
    rng=np.random.default_rng(seed)
    w=rng.normal(size=(WIDTH,WIDTH*RAILS))
    w/=np.linalg.norm(w,axis=1)[:,None]
    x=rng.normal(size=(calls,RAILS,WIDTH)) if input_vectors is None else np.asarray(input_vectors)
    if x.shape!=(calls,RAILS,WIDTH):
        raise ValueError("Expected one independent 1024-dimensional input per call.")
    sig=x@U.T
    target=((x.reshape(calls,-1)@w.T)@U.T)
    masks=(U@w.reshape(WIDTH,RAILS,WIDTH).transpose(1,0,2))@U.T
    sigtime=fs*np.fft.ifft(sig,n=fs,axis=-1)
    ptime=fs*np.fft.ifft(masks,n=fs,axis=-1)
    tt=np.einsum('dkt,cdt->ckt',ptime,sigtime.conj(),optimize=True)
    np.testing.assert_allclose(tt.mean(axis=2),target,atol=3e-12)
    # Exact zero-padded time convolution then running-sum antiderivative
    # on M=256 analytical FIR tap phases when fs is a multiple of that pitch.
    width=max(1,round(walkoff*fs))
    extended=np.pad(tt,((0,0),(0,0),(width, width)))
    acc=np.cumsum(extended,axis=-1)
    source=(acc[...,width:]-acc[...,:-width])/width
    return source,target


class Probe:
    def __init__(self,seed,fs=512,calls=4):
        self.fs=fs
        self.source,self.target=fresh_probes(seed,calls,fs)
        self.t=np.arange(3*fs)/fs-1
        self.ref=np.zeros((calls,3*fs),complex)
        self.ref[:,fs:2*fs]=np.fft.ifft(self.target,n=fs,axis=-1)*fs

    @lru_cache(maxsize=20)
    def records(self,R,anchor,hold,release,copy_products=(1.,),pump_compensation=None):
        fs=self.fs
        # Sum delayed source records, as the existing 256 taps/T finite FIR.
        count=round(hold*256)
        if fs%256 or not np.isclose(count,hold*256):
            raise ValueError("Unrepresentable discrete FIR.")
        times=np.arange(3*fs) - fs + round(release*fs)
        taps=fs//256
        # Treated as source scaled by H to compensate finite pulse collection;
        # that pump charge is explicitly added to the screening estimate below.
        source=self.source
        if len(copy_products)>1:
            shape=source.shape[:-1]+(source.shape[-1]+(len(copy_products)-1)*fs,)
            repeat=np.zeros(shape,complex)
            for k,weight in enumerate(copy_products):
                repeat[...,k*fs:k*fs+source.shape[-1]]+=weight*source
            source=repeat
        extent=source.shape[-1]+taps*(count-1)
        data=np.zeros((self.source.shape[0],F,extent+taps),complex)
        data[...,taps:taps+source.shape[-1]]=source
        for m in range(taps):
            data[...,m::taps]=np.cumsum(data[...,m::taps],axis=-1)
        pos=times+taps
        hi=data[...,np.clip(pos,0,data.shape[-1]-1)]
        lo=data[...,np.clip(pos-count*taps,0,data.shape[-1]-1)]
        compensation=hold if pump_compensation is None else pump_compensation
        filtered=(hi-lo)*(compensation/hold/256.)
        out=[]
        for o in range(R):
            logical=np.arange(o,F,R)
            physical=logical-o+anchor
            carriers=np.exp(2j*np.pi*physical[:,None]*self.t)
            out.append(np.einsum('cft,ft->ct',filtered[:,logical],carriers))
        return np.stack(out)

    def verify_fit(self,R,s,hold,release,preemph):
        fields=self.records(R,s.anchor_offset,hold,release)*preemph[:,None,None]
        emitted=reassemble(fields,s)
        gated=np.zeros_like(emitted)
        gated[:,self.fs:2*self.fs]=emitted[:,self.fs:2*self.fs]
        scale=np.vdot(self.ref,gated)/np.vdot(self.ref,self.ref)
        residual=np.linalg.norm(gated-scale*self.ref)/np.linalg.norm(self.ref)
        return float(abs(scale)),float(residual/max(abs(scale),1e-12))


def screen(seed=97241, count=4):
    probe=Probe(seed,calls=count)
    trials=[]
    for R in (2,4):
        for anchor,mode,mm,route_mm,ramp_width in product(
                (range(1) if R==2 else range(2)),('interleaver','star'),
                (6.,10.,15.,20.),(4.5,8.,12.),(1.50,1.875,2.25)):
            s=OutputSettings(fold=R,anchor_offset=anchor,mode=mode,electrode_mm=mm,
                router_length_mm=route_mm,ramp_width_words=ramp_width,
                router_width_words=2.05 if mode=='interleaver' else 1.5)
            site=output_cost(s)
            preemph=output_preemphasis(s)
            for hold in (1.625,1.875,2.,2.25,2.5,2.75,3.):
                extra=(1-1/R)/2 if mode=='interleaver' else 0.
                release=round((hold/2+extra+.0625)*16)/16.
                gain,error=probe.verify_fit(R,s,hold,release,preemph)
                mult=(hold/2)**2*float(np.mean(preemph**2))/gain**2
                energy=4.5618021*mult+3.0462769+site['rf_fj_mac']
                trials.append(dict(fold=R,anchor=anchor,hold=hold,release=release,
                    mode=mode,mm=mm,route_mm=route_mm,ramp_width=ramp_width,
                    route_width=s.router_width_words,section_optical_ratio=mult,
                    rf_added=site['rf_fj_mac'],area_added=site['area_mm2_dense'],
                    error_after_scalar=error,source_to_target_gain=gain,
                    predicted_fj=energy))
    return trials


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=HERE/'output_trials.json'); p.add_argument('--seed',type=int,default=97241);p.add_argument('--calls',type=int,default=4)
    a=p.parse_args()
    z=screen(a.seed,a.calls)
    winners=[]
    for R,bound in product((2,4),(.05,.075,.10,.15,.25)):
        possible=[t for t in z if t['fold']==R and t['error_after_scalar']<=bound]
        if possible:winners.append(dict(error_limit=bound,**min(possible,key=lambda x:x['predicted_fj'])))
    result=dict(seed=a.seed,calls=a.calls,trials=len(z),winners=winners)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    for w in winners: print(w,flush=True)
if __name__=='__main__':main()
