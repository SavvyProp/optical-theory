"""Serial double-DFG row reader with a bounded-rate temporal-mode cavity."""
import json
from pathlib import Path
import numpy as np

N, M, seed = 64, 2048, 271102
T, tau, slot = 40., 5., 400.
r0, r2, lap_db = .65, .8, .15
rng = np.random.default_rng(seed)
t = (np.arange(M)+.5)*T/M
f = np.fft.fftfreq(M)*M
rows = []

def capture(kind):
    if kind == 'clipped':
        k = 1/np.maximum(t,tau)
        integral = np.where(t<tau,(tau-t)/tau+np.log(T/tau),np.log(T/t))
    else:
        k = 1/(t+tau)
        integral = np.log((T+tau)/(t+tau))
    return np.sqrt(T*k)*np.exp(-integral/2)

def response(h):
    p = np.fft.ifft(h,n=M,axis=-1)*M
    a = abs(p)
    return p*np.sinh(a)/np.maximum(a,1e-100)

def transfer(w, kind, compile_mask):
    c = capture(kind)
    h = r0*w.astype(complex)
    for _ in range(90 if compile_mask else 0):
        y = np.fft.fft(response(h)*c,axis=-1)[:,:N]/(M*c.mean())
        err = r0*w-y
        if abs(err).max()<1e-10:
            break
        h += .22*err
    g = response(h)
    selected = np.fft.fft(g*c,axis=-1)[:,:N]/M
    # DFG2 conjugates the captured scalar. Time-reversed release envelope.
    release = np.fft.fft(c[::-1])/M
    i,j = np.indices((N,N))
    synthesis = release[(i-j)%M]
    scale = 10**(-lap_db*(N-1)/20)/N*np.sinh(r2)
    raw = scale*synthesis@selected.conj()
    nominal = scale*r0*c.mean()**2
    # Sum powers for a white simultaneous input, first-guide output before capture.
    useful_fraction = np.linalg.norm(selected)**2/(N*np.sum(np.mean(abs(g)**2,axis=1)))
    return raw/nominal, np.sum(abs(h)**2), useful_fraction, nominal

W = rng.normal(size=(2,N,N))/np.sqrt(N)
X = (rng.normal(size=(N,8))+1j*rng.normal(size=(N,8)))/np.sqrt(2)
def rms(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))

for kind,compiled in [('clipped',False),('clipped',True),('offset',True)]:
    (a,p,frac,g),(b,q,_,_) = [transfer(w,kind,compiled) for w in W]
    for B in [1,8]:
        x=X[:,:B]
        y=W[0]@x
        z=W[1]@y
        rows.append(dict(layout='serial cavity double DFG',capture=kind,compiled=compiled,B=B,
            useful_macs_each_stage=N*N*B,area_mm2=None,area_kind='unknown',area_ledger='see ledger below',
            physical_scope='prepared data and pumps to native port including gain die',
            complex_pair_rms=rms(b@a@x,z),real_pair_rms=rms(b@a@x.real,z.real),
            single_stage_rms=rms(a@x,y),min_projected_stage_gain_db=min(
            20*np.log10((np.sum(u.conj()*v,axis=0)/np.sum(abs(u)**2,axis=0)).real.min())
            for u,v in [(y,a@x),(W[1]@(a@x),b@(a@x))]),
            capture_fraction_first_guide=frac,unrestored_gain_db=20*np.log10(g),
            pump_optical_pj_per_stage=[(e+N*r2**2)/10 for e in (p,q)],
            fresh_pump_wall_fj_mac=[1000*(e+N*r2**2)/10/.25/N**2 for e in (p,q)]))
Path('measurements.json').write_text(json.dumps(dict(settings=dict(seed=seed,N=N,M=M,slot_ps=slot,
    pitch_GHz=25,window_ps=T,cap_lifetime_ps=tau,row_strength=r0,read_strength=r2,
    loss_db_each_return=lap_db,assumed_r_squared_per_pJ=10),rows=rows),indent=2)+'\n')
