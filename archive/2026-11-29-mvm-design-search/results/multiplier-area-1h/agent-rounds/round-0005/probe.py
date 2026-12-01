"""Opposite idler slips on two Fourier SFG branches; no timed phase registers."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/cadmium/projects/optical-theory')
POST = ROOT/'results/multiplier-3h/post-window-width'
SEED, N = 52891, 64
DB = [0.46, 0.56]  # 0.4/0.5 dB archived return plus two 0.03 dB gates
K = np.arange(N)
D = K[:, None] - K + N - 1
OUT = K + N - 1
pitch = .015
def geometry():
    ref = json.loads((POST/'fourier64-two-branch-footprint.json').read_text())
    sites = {k:[v['count'],v['site_mm2_each']] for k,v in
             ref['nominal_with_masks_supplied_on_every_visit']['floorplan']['devices'].items()}
    # 8 SFG switches, 2 common input replica splitter/recombiner switches,
    # 1 post-combination crop, no DFG return or phase register.
    sites['eo_gate_including_guard_and_register_selectors'][0] = 11
    sites['carrier_trim'][0] = 4
    c = .299792458/2.2
    lengths = {'two_native_returns':[400*c-13]*2,
               'opposite_idler_returns':[(400+d)*c-13 for d in [-.625,.625]],
               'replica_delay':[40*c]}
    def price(track,route):
        devices=sum(n*a for n,a in sites.values())
        delay=sum(4*(.25**2+track*l/np.pi) for p in lengths.values() for l in p)
        return (devices+delay)*route
    return dict(area_kind='lower_bound',area_mm2=price(pitch,1.3),area_ledger='geometry',
          physical_scope='prepared ports through native bare gain die, nominal reservations. Filter internals and paths, end couplings and measured extinction unresolved.',
          sites_count_unit_mm2=sites,passive_lengths_mm=lengths,site_total_mm2=sum(n*a for n,a in sites.values()),
          bend_radius_mm=.25,track_pitch_mm=pitch,routing_multiplier=1.3,
          independent_sensitivity_mm2={'track_10um':price(.010,1.3),'track_25um':price(.025,1.3),
          'routing_15pct':price(pitch,1.15),'routing_45pct':price(pitch,1.45)})
GEO=geometry()
def program(w,depth):
    # Middle 40 ps starts a half-period into two identical replicas.
    padded = np.zeros((2*N-1,N),complex)
    padded[D, K[:,None]] = w * (-1.)**OUT[:,None]
    coef = np.fft.fft(padded,axis=1)/N
    plan=[]
    counts=np.bincount(np.r_[np.arange(depth),-np.arange(depth)]%N,minlength=N)
    for sign in [1,-1]:
        s=sign*np.arange(depth-1,-1,-1)
        remaining=abs(s)
        loss=10**(-(DB[0]*(depth-1-remaining)+DB[1]*remaining)/20)
        # Absolute idler frequency has constant offset N-1 from row index.
        masks=coef[:,s%N].T*np.exp(-2j*np.pi*s*(N-1)/N)[:,None]
        plan.append((s,masks/(counts[s%N]*loss)[:,None],loss))
    return plan

def transfer(plan):
    a=np.zeros((N,N),complex)
    for s,masks,loss in plan:
        for m,q,g in zip(s,masks,loss):
            a+=g*q[D]*np.exp(2j*np.pi*OUT*(.5+m/N))[:,None]
    return a

def rel(a,b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)
def inputs(rng,B):
    w=rng.normal(size=(2,N,N))
    w/=np.linalg.norm(w,axis=-1,keepdims=True)
    x=rng.normal(size=(N,B))+1j*rng.normal(size=(N,B))
    return w,x/np.sqrt(2)
def main():
    rng=np.random.default_rng(SEED)
    rows=[]
    for B in [1,4]:
        (w,v),x=inputs(rng,B)
        for depth in [32,33]:
            a,b=[transfer(program(t,depth)) for t in (w,v)]
            rows.append(dict(layout='opposite-slip',B=B,visits_per_branch=depth,model='isolated ideal flat duplicate guard, calibrated weak SFG + scalar DFG and restoration; algebraic only',useful_MACs_per_stage=N*N*B,
              IQ_cascade_rms=rel(b@a@x,v@w@x),signed_cascade_rms=rel(b@a@x.real,v@w@x.real),
              basis_error=rel(a,w),phase_modes=len(set(np.r_[np.arange(depth),-np.arange(depth)]%N)),
              **{k:GEO[k] for k in ['area_kind','area_mm2','area_ledger','physical_scope']}))
    Path('measurements.json').write_text(json.dumps(dict(seed=SEED,settings=dict(width=N,pitch_GHz=25,
         input_return_db=DB[0],idler_return_db=DB[1]),geometry=GEO,rows=rows),indent=2)+'\n')
if __name__=='__main__': main()
