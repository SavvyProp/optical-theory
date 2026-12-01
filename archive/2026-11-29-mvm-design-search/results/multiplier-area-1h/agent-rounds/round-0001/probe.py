"""Fold eight ordinary-Toeplitz Fourier branches onto one traveling SFG guide."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/cadmium/projects/optical-theory')
WIDTH = 64
BRANCHES = 8
SEED = 270164
rng = np.random.default_rng(SEED)
rows = []

def split_fields(power_loss_db):
    # Fractions of remaining energy extracted. Last branch empties loop.
    b = np.arange(BRANCHES)
    return 10**(-power_loss_db*b/20) / np.sqrt(BRANCHES)

def transfer(w, loss_in, loss_out, correct):
    n = len(w)
    i,j = np.indices(w.shape)
    d = i-j+n-1
    diag = np.zeros((2*n-1,n), complex)
    diag[d,j] = w
    masks = np.fft.ifft(diag,axis=1)
    eff = BRANCHES*split_fields(loss_in)*split_fields(loss_out)[::-1]
    pump = 0.
    out = np.zeros_like(w, complex)
    for m in range(n):
        b = m//(n//BRANCHES)
        h = masks[:,m]/(eff[b] if correct else 1)
        pump += np.vdot(h,h).real
        out += eff[b]*h[d]*np.exp(-2j*np.pi*m*j/n)
    return out, pump/np.sum(abs(masks)**2)

def rms(x,y):
    return float(np.linalg.norm(x-y)/np.linalg.norm(y))

def write():
    Path('measurements.json').write_text(json.dumps(dict(seed=SEED, settings=dict(
        pitch_GHz=25,packet_ps=40,width=WIDTH,branches=BRANCHES,slot_ps=100,
        sfg_lap_slots=9, precision_scope='complex weak transfer with serial fan-out and collection loss, no noise or saturation'),rows=rows),indent=2)+'\n')

for B in [1,4]:
    w,v = rng.normal(size=(2,WIDTH,WIDTH))
    w /= np.linalg.norm(w,axis=1)[:,None]
    v /= np.linalg.norm(v,axis=1)[:,None]
    x = rng.uniform(-np.sqrt(3),np.sqrt(3),(WIDTH,B))
    iq = (x+1j*rng.normal(size=x.shape))/np.sqrt(2)
    for fix in [False,True]:
        a,p=transfer(w,.35,.65,fix)
        b,q=transfer(v,.35,.65,fix)
        target=v@w@x
        rows.append(dict(layout='time-folded-eight',B=B,useful_MACs_per_stage=WIDTH**2*B,
            compensation=fix,area_mm2=None,area_kind='unknown',area_ledger='floorplan pending; includes serial replication, registration, fan-in and native return',
            physical_scope='one optical stage supplied combs to native output',single_rms=rms(a@x,w@x),
            signed_cascade_rms=rms(b@a@x,target),IQ_cascade_rms=rms(b@a@iq,v@w@iq),
            projected_cascade_db=float(20*np.log10(abs(np.vdot(target,b@a@x))/np.vdot(target,target).real)),
            relative_fresh_pump_energy=[p,q]))
write()
