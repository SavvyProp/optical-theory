"""Physical isolated-window SFG recurrence, fixed-tone DFG and native amplifier."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from probe import N, OUT, DB, GEO, SEED, ROOT, program, rel, inputs, transfer
sys.path.insert(0,str(ROOT/'results/multiplier-3h/semantic/sfg'))
from inverse_program import COUPLING, PUMP_PHOTON_FJ
from grouped_circular_stress import to_time, depleted
from nonlinear_compiler import iterate
from cascade_gain import calibration_gain

BRIGHT, SLOPE, ETA, UP = 200000., 4., .756, 10
NS = N*UP
# 2 replica routing devices (.03 dB each), 2 initial/final SFG gates, common
# crop gate, shared filter/terminal/output access allowance. Split/combiner
# amplitudes applied separately. No gain credit from discarded fields.
PASS_DB=.75
PASS=10**(-PASS_DB/20)
def pumps(w,db):
    p=program(w,33)
    gain=10**(db/20)*np.sqrt(ETA)*PASS
    scale=np.sqrt(2)*2/(gain*COUPLING*np.sqrt(SLOPE))
    return [(s, np.tile(to_time(m*scale,NS),(1,2))) for s,m,g in p]

def sfg(p,x,model,guard=True,edge=1.5,time_input=False,full_output=False):
    base=(x if time_input else to_time(x,NS))*np.sqrt(BRIGHT)/2 # 3 dB replica, 3 dB branch split
    data0=np.tile(base,(1,2))
    if not guard:
        data0[:,:NS//2]=0
        data0[:,3*NS//2:]=0
    total=np.zeros((len(x),NS),complex)
    t=(np.arange(NS)+.5)*40/NS
    crop=ndtr(t*2.563/edge)*ndtr((40-t)*2.563/edge) if edge else 1.
    for sign,(_,qs) in zip([1,-1],p):
        data=data0.copy()
        raw=np.zeros_like(data)
        for idx,q in enumerate(qs):
            if model=='weak':
                raw+=data*(COUPLING*np.sqrt(SLOPE)*q)
            elif model=='rotation':
                angle=abs(q)*COUPLING*np.sqrt(SLOPE)
                cross=q*COUPLING*np.sqrt(SLOPE)*np.sinc(angle/np.pi)
                data,raw=np.cos(angle)*data-cross.conj()*raw,cross*data+np.cos(angle)*raw
            else:
                data,raw=depleted(data,q,raw,SLOPE,8)
            if idx+1<len(qs):
                data*=10**(-DB[0]/20)
                moved=np.zeros_like(raw)
                if sign>0:moved[:,:-UP]=raw[:,UP:]
                else:moved[:,UP:]=raw[:,:-UP]
                raw=moved*10**(-DB[1]/20)
        total+=raw[:,NS//2:3*NS//2]*crop/np.sqrt(2)
    raw=np.fft.fft(total,axis=1)/NS*PASS
    return (total*PASS if full_output else raw[:,OUT]),np.sum(abs(raw[:,OUT])**2)/np.sum(abs(raw)**2)
def before(p,x):
    raw,keep=sfg(p,x,'depleted')
    tone=-np.arcsin(np.sqrt(ETA))/(COUPLING*np.sqrt(SLOPE))
    wave=to_time(raw,NS)
    native,_=depleted(np.zeros_like(wave),tone,wave,SLOPE,8)
    return (np.fft.fft(native,axis=1)[:,:N]/NS/np.sqrt(BRIGHT),keep,
            sum(np.sum(abs(q)**2)/NS for s,q in p)*PUMP_PHOTON_FJ/1000,
            tone**2*PUMP_PHOTON_FJ/1000)
def row_common():
    return {k:GEO[k] for k in ['area_kind','area_mm2','area_ledger','physical_scope']}
def physical(seed,B,db=27.,fit=7,profile='IQ'):
    rng=np.random.default_rng(seed)
    ws,x=inputs(rng,B)
    if profile=='real':x=x.real*np.sqrt(2)
    z=x.T
    truth=z@ws[0].T@ws[1].T
    noise=np.random.default_rng(seed+71)
    stages=[]
    for w in ws:
        def response(c):
            raw,_=sfg(pumps(c,db),np.eye(N),'rotation')
            return (raw*np.sqrt(ETA/BRIGHT)*10**(db/20)).T
        c,h,_=iterate(w.astype(complex),w,response,fit,4)
        p=pumps(c,db)
        cal=(rng.normal(size=(6,N))+1j*rng.normal(size=(6,N)))/np.sqrt(2)
        pre,_,_,_=before(p,cal)
        bias,_,factory=calibration_gain(N,10**(db/10),BRIGHT,30.,30.,.35,3.01,pre[:,None,:],
                                        (cal@w.T)[:,None,:],.03)
        amp=factory(bias+.12)
        pre,keep,wp,rp=before(p,z)
        target=z@w.T
        noisy=[];clean=[];wall=[]
        for zz in pre:
            y,yn,draw,*_=amp.step(zz[None,:],noise)
            noisy.append(yn[0]);clean.append(y[0]);wall.append(draw)
        z=np.array(noisy); clean=np.array(clean)
        def proj(field):
            return np.sum(field*target.conj(),axis=1)/np.sum(abs(target)**2,axis=1)
        wall_pj=(wp+rp)/.25+np.mean(wall)
        stages.append(dict(calibration_basis_history=h,preamp_projection_db=(20*np.log10(abs(proj(pre)))).tolist(),
            loaded_projection_db=(20*np.log10(abs(proj(clean)))).tolist(),
            projection_phase_deg=np.angle(proj(clean),deg=True).tolist(),single_noisy_rms=rel(z,target),
            gain_bias_db=bias+.12,kept_raw_band_power_fraction=keep,weight_optical_pJ=wp,
            tone_optical_pJ=rp,amplifier_incremental_wall_pJ=np.mean(wall),partial_wall_pJ_vector=wall_pj,
            partial_fJ_MAC=wall_pj*1000/N**2, output_mean_photons_per_native_tooth=BRIGHT*np.mean(abs(z)**2)))
    return dict(layout='opposite-slip',model='isolated depleted SFG and DFG, finite gate, ideal native band projection, saturated amplifier and ASE',B=B,
      profile=profile,seed=seed,compiler_gain_db=db,fit_iterations=fit,useful_MACs_per_stage=N**2*B,
      two_stage_rms=rel(z,truth),stages=stages,**row_common())
def save(row):
    path=Path('measurements.json');d=json.loads(path.read_text());d['rows'].append(row)
    path.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    w,x=inputs(np.random.default_rng(SEED),4)
    for gu in [False,True]:
        p=pumps(w[0],27)
        z,_=sfg(p,x.T,'weak',guard=gu,edge=0)
        err=rel(z*10**(27/20)*np.sqrt(ETA/BRIGHT),x.T@w[0].T)
        save(dict(layout='opposite-slip',model='isolated weak SFG recurrence',double_packet=gu,B=4,single_IQ_rms=err,
                  useful_MACs_per_stage=N**2*4,**row_common()))
        if gu:assert err<1e-10
    for args in [(SEED+1,1,27,0,'real'),(SEED+1,1,27,8,'real'),(SEED+2,4,27,8,'IQ')]:
        row=physical(*args);save(row)
        print(args,row['two_stage_rms'],[(r['partial_fJ_MAC'],min(r['loaded_projection_db'])) for r in row['stages']],flush=True)
