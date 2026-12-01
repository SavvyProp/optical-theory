"""Size group-delay resets and guide length against all programmed frequency pairs."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
C_MM_PS = .299792458
NG_P, NG_S, NG_I = 2.447, 2.437, 2.281

@dataclass(frozen=True)
class Coupon:
    length_mm: float = 4.
    segments: int = 1
    native_db_cm: float = .5
    high_db_cm: float = 1.
    reset_native_db: float = .15
    reset_high_db: float = .25
    # Assumed lossless peak normalized SFG efficiency, in inverse W cm^2.
    eta: float = 5.6
    reset_phase_rad: float = 0.
    reset_fraction_error: float = 0.

def walks(d):
    p=getattr(d,'ng_high',NG_P);s=getattr(d,'ng_signal',NG_S);i=getattr(d,'ng_idler',NG_I)
    return ((p-s)*d.length_mm/C_MM_PS,(i-s)*d.length_mm/C_MM_PS)

def cold(d):
    return (d.length_mm/10*d.native_db_cm+(d.segments-1)*d.reset_native_db+getattr(d,'native_mux_db',0.),
            d.length_mm/10*d.high_db_cm+(d.segments-1)*d.reset_high_db)

def strength(d,pitch):
    # Power-normalized SFG -> high-pump, near-degenerate photon coupling.
    return d.eta*(d.length_mm/10)**2 / (4*(1000/pitch))

def pump_profile(d):
    j=np.arange(d.segments)
    losses=(j+.5)/d.segments*d.high_db_cm*d.length_mm/10+j*d.reset_high_db
    return 10**(-losses/20)

def analyze(d, modes, teeth, stride, pitch, visits, tap=1.):
    # Output rows belong to a single output guide's group. A fabricated
    # per-guide center is permitted. All input blocks have to reach that guide.
    j=np.arange(teeth)-(teeth-1)/2
    if stride==-1:
        cols=np.arange(modes*teeth)-(modes*teeth-1)/2
        j=j*modes
    else:
        cols=(j[None,:]+stride*(np.arange(modes)[:,None]-(modes-1)/2)).ravel() if stride else j
    tp,ti=walks(d)
    x=(tp*cols[None,:]+(tp-ti)*j[:,None])*(pitch/1000)
    z=x/d.segments
    s=np.arange(d.segments)
    power=pump_profile(d)
    h=(np.sinc(z)*np.sum(power*np.exp(1j*(2*np.pi*z[...,None]*d.reset_fraction_error+d.reset_phase_rad)*s),axis=-1)/d.segments)
    inv=1/np.maximum(abs(h)**2,1e-15)
    act,high=cold(d)
    path_field=tap*10**(-act/20)+(1-tap)*10**(-.025/20)
    # Identical signal/idler active paths. One visit generates the idler while
    # V-1 preserve either the input or the accumulated result in the cold path.
    work=10**(act/10)/(max(path_field,1e-25)**(2*(visits-1))*tap**2)
    return dict(modes=modes,teeth=teeth,stride=stride,width=modes*teeth,pitch=pitch,
                visits=visits,tap=tap,coupon=asdict(d),native_visit_db=act,pump_visit_db=high,
                walk_ps=[tp,ti],all_pair_count=(modes*teeth)**2,
                mean_inverse_power=np.mean(inv),max_inverse_power=np.max(inv),
                weakest_amplitude=np.min(abs(h)),below_minus20db_fraction=np.mean(abs(h)<.1),
                center_slope_per_pj=strength(d,pitch),
                equal_dense_effective_slope_per_pj=strength(d,pitch)/np.mean(inv)/work,
                worst_entry_effective_slope_per_pj=strength(d,pitch)/np.max(inv)/work)

def main():
    geometries=[(2,32,0,16),(2,64,0,32),(4,32,0,16),(4,64,0,32),
                (8,8,13,8),(10,10,13,10),(10,10,15,10),(12,12,17,12),(8,16,21,16),
                (8,8,-1,8),(10,10,-1,10),(12,12,-1,12)]
    best={};extrema={}
    for m,k,s,v in geometries:
        for pitch in (12.5,25.,40.,50.):
            for label,low,high,reset,hr in [('lossless-envelope',0.,0.,0.,0.),
                                           ('projected-low',.5,1.,.12,.2),
                                           ('projected-mid',1.,2.,.35,.55),
                                           ('reported-native-loss',20.,20.,.35,.55)]:
                max_j=0
                for l in (1.5,2.,3.,4.,5.,6.,7.,8.,9.,10.,12.):
                    for j in (1,2,3,4,6,8):
                        for tap in ((.35,.60,1.) if label!='lossless-envelope' else (1.,)):
                            d=Coupon(l,j,low,high,reset,hr,reset_fraction_error=.02 if j>1 else 0.)
                            r=analyze(d,m,k,s,pitch,v,tap)
                            for metric in ('equal_dense_effective_slope_per_pj','worst_entry_effective_slope_per_pj'):
                                key=f'{m}x{k}-stride{s}-{pitch}-{label}-{metric}'
                                if key not in best or r[metric]>best[key][metric]:best[key]=r
                            max_j+=1
                extrema[f'{m}x{k}-{s}-{pitch}-{label}']=max_j
    (HERE/'aperture-grid.json').write_text(json.dumps(dict(trials=sum(extrema.values()),best=best),indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()
