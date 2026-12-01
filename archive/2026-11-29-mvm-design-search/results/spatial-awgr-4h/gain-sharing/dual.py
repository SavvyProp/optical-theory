"""Share one saturated optical amplifier between each pair of native spatial rails."""
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
import sys
import math

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'modes'))
from ring import Ring, Config, replay
from weak import HPJ, site_prices


@dataclass(frozen=True)
class Polarization:
    psr_loss_db: float = .55
    psr_isolation_db: float = 31.
    polarization_gain_db: float = .9
    differential_delay_fs: float = 20.
    henry_factor: float = 1.
    residual_gain_db: float = .05
    psr_mm2: float = .02
    calibrate: bool = True


def jones(leak, phase):
    a, b = math.sqrt(1-leak**2), leak * np.exp(1j*phase)
    return np.array([[a, b], [-b.conjugate(), a]])


class DualRing(Ring):
    def __init__(self, config, seed, *, pol):
        super().__init__(config, seed)
        if self.m % 2:
            raise ValueError("Dual-polarization sharing requires a pair of spatial outputs")
        self.pol = pol
        rng = np.random.default_rng(seed + 87439)
        leak = 10**(-pol.psr_isolation_db/20)
        self.enter = np.stack([jones(leak, rng.uniform(0, 2*np.pi)) for _ in range(self.m//2)])
        self.leave = np.stack([jones(leak, rng.uniform(0, 2*np.pi)) for _ in range(self.m//2)])
        self.psr = 10**(-pol.psr_loss_db/20)
        self.pol_g = 10**(np.array([.5, -.5]) * pol.polarization_gain_db/10)
        delay = pol.differential_delay_fs * config.spacing_ghz * 1e-6
        self.delay = np.exp(-2j*np.pi * (self.f-self.mid) * delay)
        self.drift = 10**(np.array([.5, -.5]) * pol.residual_gain_db/10)
        self.fast_gain = np.sqrt(self.pol_g * self.drift)[None,None,:,None]

    def program(self, w):
        # Compile the measured two-by-two static Jones response into the existing
        # dense weights. The physical output then has the specified real matrix.
        blocks = w.reshape(self.m//2, 2, self.k, self.n)
        if self.pol.calibrate:
            small = self.psr**2 * (self.leave @ np.diag(np.sqrt(self.pol_g)) @ self.enter)
            blocks = np.einsum('gij,gjkl->gikl', np.linalg.inv(small), blocks)
        super().program(blocks.reshape(self.n,self.n))

    def amplify(self, pre, state, rng):
        c = self.c
        s, m, samples = pre.shape
        pre = pre.reshape(s,m//2,2,samples)
        field = self.psr * np.einsum('gij,sgjt->sgit',self.enter,pre)
        field[:,:,1,:] = self.advance(field[:,:,1,:], self.delay)
        source = field * self.fast_gain
        gain0 = np.exp(state[:,::2,None])
        en = np.sum(abs(source)**2, axis=2) * c.bright * HPJ/self.fs
        acc = np.cumsum(en,axis=-1)
        if np.max(acc) / c.sat_pj > 100:
            return None,None,None,None,None
        total = c.sat_pj*np.log1p(gain0*np.expm1(acc/c.sat_pj))
        bins = np.diff(total, axis=-1, prepend=0.)
        g = np.maximum(1., np.divide(bins, en, out=np.broadcast_to(gain0,en.shape).copy(), where=en>1e-16))
        incoming = np.sum(abs(field)**2, axis=(2,3))*c.bright*HPJ/self.fs
        extracted = total[...,-1] - incoming
        base = math.log(10)/10 * min(c.cap_db,c.gain_db+c.trim_db)
        new = base + (state[:,::2]-extracted/c.sat_pj-base)*.35**(self.issue_ns/1.2)
        # Lock constant output phase. Gain compression modulates the carrier
        # phase differently within each pulse and cannot be statically removed.
        chirp = np.exp(-.5j*self.pol.henry_factor*np.log(g/gain0))
        amplified = source * (np.sqrt(g)*chirp)[:,:,None,:]
        def output(x):
            y = self.psr * np.einsum('gij,sgjt->sgit',self.leave,x)
            return self.advance(y.reshape(s,m,samples), self.out_filter)
        clean = output(amplified); noisy = clean
        gp = g[:,:,None,:]*(self.pol_g*self.drift)[None,None,:,None]
        if c.noise:
            nsp = c.nsp - (.5 if c.vacuum else 0.)
            sigma = np.sqrt(self.fs*nsp*np.maximum(0.,gp-1)/(2*c.bright))
            z = sigma*(rng.normal(size=pre.shape)+1j*rng.normal(size=pre.shape))
            noisy = clean + output(z)
        # Incremental amplifier work is charged *before* the output PSR. The
        # ASE budget here is restricted to the modeled native terminal band.
        ase = HPJ * np.mean(gp[...,self.sl]-1)*c.nsp*np.sum(self.out_filter**2)/3*m
        return noisy,clean,np.repeat(new,2,axis=1),extracted.sum(axis=1).mean()/.121,ase/.121


def run(c,pol,seed,calls,streams,kind):
    r = replay(c,seed,calls,streams,kind,engine=partial(DualRing,pol=pol))
    r['polarization'] = asdict(pol)
    half = c.modes//2
    r['gain_dice'] = half
    r['psrs'] = 2*half
    if 'site_delay_facet_mm2' in r:
        r['site_delay_facet_mm2'] += half*(2*pol.psr_mm2 - site_prices()['gain_die'])
    return r
