"""Isolated full field through both stages. Causal two-pole filters and shared slot clock."""
import numpy as np
from scipy.signal import lfilter
import loaded as l
from inverse_program import PHOTON_PJ, SOA
from loaded_amplifier import Amplifier

ALIGN=False

def band(field,center,bw):
    # Two ideal equal optical envelope poles with dc gain one. Each section
    # has amplitude down 3 dB at +/-bw THz in the continuous-time limit.
    # Two bilinear one-pole sections, with prewarping at the specified corner.
    axis=np.arange(l.NS)
    osc=np.exp(2j*np.pi*center*axis/l.NS)
    v=field*osc.conj()
    dt=40/l.NS
    a=np.tan(np.pi*bw*dt)
    delay=round(1/a) if ALIGN else 0 # dc group delay of the two sections, samples
    if delay:
        v=np.pad(v,[(0,0)]*(v.ndim-1)+[(0,delay)])
    for _ in range(2):
        v=lfilter([a/(1+a),a/(1+a)],[1,(a-1)/(a+1)],v,axis=-1)
    return v[...,delay:delay+l.NS]*osc

def preamp(p,wave,model,bw):
    raw,_=l.sfg(p,wave,model,time_input=True,full_output=True)
    # The two-pole filter's impulse response includes delay, end cropping
    # occurs at the slot boundary. Full spectrum enters broad fixed-tone DFG.
    raw=band(raw,l.N-1+(l.N-1)/2,bw)
    raw*=np.exp(-2j*np.pi*(l.N-1)*np.arange(l.NS)/l.NS)
    tone=-np.arcsin(np.sqrt(l.ETA))/(l.COUPLING*np.sqrt(l.SLOPE))
    if model=='depleted':
        out,_=l.depleted(np.zeros_like(raw),tone,raw,l.SLOPE,8)
    else:
        out=raw*np.sqrt(l.ETA)
    return out/np.sqrt(l.BRIGHT)

def receiver(pre,amp,rng,bw,ase):
    clean=[];noisy=[];draw=[]
    for f in pre:
        en=abs(f)**2*l.BRIGHT*PHOTON_PJ/l.NS
        inc=np.cumsum(en)
        accum=l.np.log1p(np.exp(amp.state[0])*np.expm1(inc/amp.sat))*amp.sat
        delta=np.diff(accum,prepend=0.)
        g=np.maximum(1,np.divide(delta,en,out=np.full_like(en,np.exp(amp.state[0])),where=en>1e-20))
        amp.state=amp.available+(amp.state-(accum[-1]-inc[-1])/amp.sat-amp.available)*amp.rho
        y=f*np.sqrt(g)
        n=(rng.normal(size=f.shape)+1j*rng.normal(size=f.shape))/np.sqrt(2)
        z=y+n*np.sqrt(l.NS*amp.nsp*(g-1)/l.BRIGHT) if ase else y
        clean.append(band(y,(l.N-1)/2,bw));noisy.append(band(z,(l.N-1)/2,bw))
        draw.append((accum[-1]-inc[-1])/SOA)
    return np.array(clean),np.array(noisy),draw

def native(y):
    return (np.fft.fft(y,axis=-1)/l.NS)[:,:l.N]
def run(seed,B,db,bw,loss,profile,amp_states=None):
    l.DB[:]=loss
    rng=np.random.default_rng(seed)
    ws,x=l.inputs(rng,B)
    if profile=='real':x=x.real*np.sqrt(2)
    z=l.to_time(x.T,l.NS)
    stages=[];noise=np.random.default_rng(seed+71)
    for stage,w in enumerate(ws):
        def response(c):
            zz=preamp(l.pumps(c,db),l.to_time(np.eye(l.N),l.NS),'rotation',bw)
            return (native(band(zz,(l.N-1)/2,bw))*10**(db/20)).T
        c,h,_=l.iterate(w.astype(complex),w,response,12,4)
        p=l.pumps(c,db)
        cal=(rng.normal(size=(8,l.N))+1j*rng.normal(size=(8,l.N)))/np.sqrt(2)
        calpre=preamp(p,l.to_time(cal,l.NS),'depleted',bw)
        def factory(bias):
            amp=Amplifier(l.N,10**(db/10),l.BRIGHT,30,30,.35,3.01,1.,1)
            amp.available=min(3*np.log(10),amp.available+bias*np.log(10)/10)
            amp.state=np.minimum(amp.available,amp.state+bias*np.log(10)/10)
            return amp
        def gains(y,target):
            q=np.sum(native(y)*target.conj(),axis=1)/np.sum(abs(target)**2,axis=1)
            return 20*np.log10(abs(q))
        lo,hi=-2.,3.
        for _ in range(14):
            mid=(lo+hi)/2
            cy,_,_=receiver(calpre,factory(mid),np.random.default_rng(1),bw,False)
            if min(gains(cy,cal@w.T))<0:lo=mid
            else:hi=mid
        before=preamp(p,z,'depleted',bw)
        goal=native(z)@w.T
        dev=factory(hi+.04)
        if amp_states is not None and amp_states[stage] is not None:
            dev.state[:]=min(3*np.log(10),amp_states[stage])
        clean,z,draw=receiver(before,dev,noise,bw,True)
        if amp_states is not None:
            amp_states[stage]=float(dev.state[0])
        wp=sum(np.sum(abs(q)**2)/l.NS for s,q in p)*l.PUMP_PHOTON_FJ/1000
        rp=(np.arcsin(np.sqrt(l.ETA))/(l.COUPLING*np.sqrt(l.SLOPE)))**2*l.PUMP_PHOTON_FJ/1000
        wall=(wp+rp)/.25+np.mean(draw)
        stages.append(dict(basis_history=h,preamp_projection_db=gains(before,goal).tolist(),
            loaded_projection_db=gains(clean,goal).tolist(),
            calibrated_amp_bias_db=hi+.04,
            clean_projection_phase_deg=np.angle(np.sum(native(clean)*goal.conj(),axis=1),deg=True).tolist(),
            mean_native_photons_per_tooth=l.BRIGHT*np.mean(abs(native(z))**2),
            clean_out_of_native_fraction=1-np.linalg.norm(native(clean))**2/(np.linalg.norm(clean)**2/l.NS),
            received_out_of_native_fraction=1-np.linalg.norm(native(z))**2/(np.linalg.norm(z)**2/l.NS),
            weight_optical_pJ=wp,tone_optical_pJ=rp,amplifier_incremental_wall_pJ=np.mean(draw),
            partial_wall_pJ_vector=wall,partial_fJ_MAC=1000*wall/l.N**2))
    target=x.T@ws[0].T@ws[1].T
    return dict(layout='opposite-slip',B=B,seed=seed,profile=profile,useful_MACs_per_stage=B*l.N**2,
        model='isolated full-wave depleted cascade including interstage sidebands, causal envelope filters and 16 THz sampled white ASE before output filter',
        filter_slot_clock='group delay aligned' if ALIGN else 'unchanged',one_pole_corner_THz=bw,poles_per_filter=2,return_loss_db_native_idler=loss,
        target_energy_units=np.linalg.norm(target)**2,native_projected_two_stage_rms=l.rel(native(z),target),full_wave_two_stage_rms=l.rel(z,l.to_time(target,l.NS)),
        stages=stages,**l.row_common())
if __name__=='__main__':
    for aligned in [False,True]:
        ALIGN=aligned
        for B,profile,seed in [(1,'real',l.SEED+1),(4,'IQ',l.SEED+2)]:
            row=run(seed,B,26.,2.,[.30,.35],profile)
            l.save(row)
            print(B,aligned,row['full_wave_two_stage_rms'],flush=True)
    states=[None,None]
    for k in range(4):
        row=run(l.SEED+10+k,1,26.,2.,[.30,.35],'IQ',states)
        row['fresh_matrix_stream_index']=k
        l.save(row)
        print('fresh pair',k,row['full_wave_two_stage_rms'],flush=True)
