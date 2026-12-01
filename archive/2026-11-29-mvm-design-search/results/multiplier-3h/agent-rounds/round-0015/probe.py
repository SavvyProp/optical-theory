"""Causal idler-only SFG ring with through-going pump and data. Run with campaign Python -B."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
N, T, BRIGHT, SEED = 16, 40., 60000, 151126
HS = 6.62607015e-34*299792458/1.540e-6*1.e12
HP = HS*1540/860
HI = HS+HP
ANGLE, PRE, IN, OUT = .26, 4., .80, .80
TAP, INTERNAL_DB, LO, SCALE = .12, .15, 20000., 4.
NORM = np.linalg.norm


@lru_cache(None)
def device(laps, lanes, samples=512):
    # Time-domain point coupler. One packet is exactly laps idler round trips.
    size = samples//laps
    t = (np.arange(samples)+.5)/samples
    s = np.exp(2j*np.pi*np.arange(N)[:,None]*t)
    f = np.arange(1-N,(lanes-1)*N+1)
    p = np.exp(2j*np.pi*f[:,None]*t)
    read = np.exp(-2j*np.pi*N*np.arange(lanes)[:,None]*t[:size])/size
    rho = np.sqrt(1-TAP)*10**(-INTERNAL_DB/20)
    reads = int(800*laps/T)
    js = np.arange(1,reads+1)
    lo = rho**(js-1)
    lo /= NORM(lo)
    read_scale = np.sqrt(TAP/laps)*np.sum(lo*rho**js)
    # Weak, cold impulse response from each pump tone to every row/column element.
    gate = np.repeat(rho**np.arange(laps-1,-1,-1),size)
    filt = np.tile(read,(1,laps))*gate*read_scale
    h = ((filt[:,None,:]*s[None,:,:])@p.T).reshape(lanes*N,-1)
    return s,p,read,rho,js,lo,h


def coefficients(w,laps,mode,samples):
    lanes = w.shape[1]
    s,p,read,r,js,lo,h = device(laps,lanes,samples)
    goal = ANGLE*w.reshape(len(w),-1)
    inv = np.linalg.inv(h)
    if mode=='direct':
        ix = (N*np.arange(lanes)[:,None]-np.arange(N)[None,:]+N-1).ravel()
        c = np.empty_like(goal,dtype=complex)
        c[:,ix] = goal/h[np.arange(len(ix)),ix]
    else:
        c = goal@inv.T
    def transfer(c):
        z = (c@p).reshape(len(w),laps,-1)
        surv = r*np.cos(abs(z))
        later = np.flip(np.cumprod(np.flip(surv[:,1:],axis=1),axis=1),axis=1)
        product = np.concatenate((later,np.ones_like(z[:,:1]).real),axis=1)
        drive = (z*np.sinc(abs(z)/np.pi)*product).reshape(len(w),-1)
        recv = np.tile(read,(1,laps))*np.sqrt(TAP/laps)*np.sum(lo*r**js)
        return ((recv[None,:,:]*drive[:,None,:])@s.T).reshape(len(w),-1)
    if mode=='feedback':
        for _ in range(7):
            corr=(goal-transfer(c))@inv.T
            c+=corr*np.minimum(.85,.25*NORM(c,axis=1)/np.maximum(1e-15,NORM(corr,axis=1)))[:,None]
    return c, float(NORM(transfer(c)-goal)/NORM(goal)),float(np.linalg.cond(h))


def mix(s,p,i,steps):
    # Pump and signal are new on each lap, red and green data ports are distinct.
    def rhs(s,p,i):
        return -p.conj()*i,-s.conj()*i,s*p
    for _ in range(steps):
        d=1./steps
        a,b,c=rhs(s,p,i)
        e,f,g=rhs(s+d*a/2,p+d*b/2,i+d*c/2)
        h,j,k=rhs(s+d*e/2,p+d*f/2,i+d*g/2)
        l,m,n=rhs(s+d*h,p+d*j,i+d*k)
        s,p,i=s+d*(a+2*e+2*h+l)/6,p+d*(b+2*f+2*j+m)/6,i+d*(c+2*g+2*k+n)/6
    return s,p,i


def layer(mat,x,laps,lanes,mode,rng,detune,samples,steps,peak_limit):
    groups=N//lanes
    s,p,read,r,js,lo,h=device(laps,lanes,samples)
    c,fit,condition=coefficients(mat.reshape(groups,lanes,N),laps,mode,samples)
    length=.8*(.299792458/2.2)*T/laps  # mm, 80% nonlinear circumference
    slope=.008*(length/35.)**2
    prog=(c@p).reshape(groups,laps,-1)
    peak=np.max(abs(prog)**2,axis=(1,2))/(slope*T)
    factor=np.minimum(1.,np.sqrt(peak_limit/np.maximum(peak,1.e-15)))
    prog*=factor[:,None,None]
    e_opt=np.sum(abs(c*factor[:,None])**2)/slope
    photon=BRIGHT*HS*np.sum(abs(x)**2,axis=1)
    gain=np.minimum(PRE,np.maximum(1.,4./photon))
    preamp=np.mean((gain-1)*(photon+1.58*N*HS))/.121
    def noise(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2.)
    x=(x*np.sqrt(gain[:,None])+noise(x.shape)*np.sqrt(1.58*(gain[:,None]-1)/BRIGHT))/np.sqrt(PRE)
    ss=(x@s).reshape(len(x),laps,-1)
    scale=np.sqrt(HP*slope*BRIGHT*PRE*IN/groups)
    i=np.zeros((groups,len(x),ss.shape[-1]),complex)
    generated=0.
    balance=0.
    prop=r*np.exp(1j*detune)
    for j in range(laps):
        u=ss[None,:,j,:]*scale
        v=prog[:,None,j,:]
        old=prop*i
        a,b,i=mix(u,v,old,steps)
        for f0,f1 in [(u,a),(v,b)]:
            target=abs(f0)**2+abs(old)**2
            balance=max(balance,np.max(abs(abs(f1)**2+abs(i)**2-target))/max(np.max(target),1e-30))
        generated+=np.sum(abs(i)**2)*(1-r*r)
    stored=np.sum(abs(i)**2)
    # Only the tail, starting one lap after final mixing, enters the IQ receivers.
    read_factor=np.sqrt(TAP/laps)*np.sum(lo*prop**js)
    y=(i@read.T)*read_factor/scale
    total_tail=np.mean(abs(i/scale)**2,axis=-1)*TAP/laps*np.sum(r**(2*js))
    selected=np.sum(abs(y)**2)/max(np.sum(total_tail),1e-20)
    photons=BRIGHT*PRE*IN/groups*OUT/lanes
    var=(1+(photons*total_tail+200)/LO)/(photons*ANGLE**2)
    raw=y/ANGLE+noise(y.shape)*np.sqrt(var[:,:,None])
    raw=raw.transpose(1,0,2).reshape(len(x),N)
    def dac(v):
        return np.rint(np.clip(v,-SCALE,SCALE)*511/SCALE)*SCALE/511
    out=dac(raw.real)+1j*dac(raw.imag)
    rails=dict(cold_pump=1000*e_opt/.25/N**2,incoming_W=1.,pump_IQ_controls=2.,
               signal_preamp=1000*preamp/N**2,writer_carrier=1000*2*SCALE**2*BRIGHT*HS/(.4*.8*N),
               IQ_writer_drives=2*60/N,IQ_receiver=2*120/N,LO=1000*LO*HI/.25/N,clock_allowance=5000/N**2)
    return out,dict(rails_fj_mac=rails,fresh_fj_mac=sum(rails.values()),fresh_pump_optical_pJ_column=e_opt,
        programmed_peak_W=max(peak),launched_peak_W=max(peak*factor**2),minimum_pump_field_fraction=min(factor),
        weak_condition=condition,compiled_basis_rms_before_power_cap=fit,read_tail_selected_power_fraction=selected,
        selected_over_idler_loss_and_final_store=selected*stored*TAP*np.sum(r**(2*js))/
               max(generated+r*r*stored,1e-25),per_step_invariant_residual=balance,
        applied_preamp_db=(10*np.log10(gain)).tolist(),detected_photons_per_unit=photons*ANGLE**2,
        raw_nominal_gain_dB=10*np.log10(photons*ANGLE**2/BRIGHT),clipped_components=int(np.sum(abs(raw.real)>SCALE)+np.sum(abs(raw.imag)>SCALE)))


def metrics(y,t):
    e=y-t
    proj=np.sum(t.conj()*y,axis=1)/np.sum(abs(t)**2,axis=1)
    return dict(rms=NORM(e)/NORM(t),column_rms=(NORM(e,axis=1)/NORM(t,axis=1)).tolist(),
                projected_db=(20*np.log10(abs(proj))).tolist(),projected_phase=np.angle(proj).tolist(),
                full_gain_db=(20*np.log10(NORM(y,axis=1)/NORM(t,axis=1))).tolist(),
                abs_I_rms=np.mean(e.real**2)**.5,abs_Q_rms=np.mean(e.imag**2)**.5,
                first_row_abs_error=abs(e[:,0]).tolist())


def trial(seed,b,kind,laps,mode,lanes=2,detune=0.,samples=512,steps=3,peak_limit=1.e20):
    rng=np.random.default_rng(seed)
    w,v=rng.normal(size=(2,N,N))/np.sqrt(N)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(b,N)).astype(complex)
    if kind in ('IQ','null','dark'):
        x=(x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),x.shape))/np.sqrt(2)
    if kind=='null':
        x-=(x@w[0])[:,None]*w[0]/(w[0]@w[0])
    if kind=='dark':
        x[0]=np.sqrt(N)*np.linalg.svd(w)[2][-1]*(1+1j)/np.sqrt(2)
    nr=np.random.default_rng([seed,b,505])
    t=x@w.T
    y,l1=layer(w,x,laps,lanes,mode,nr,detune,samples,steps,peak_limit)
    z,l2=layer(v,y,laps,lanes,mode,nr,detune,samples,steps,peak_limit)
    m1,m2=metrics(y,t),metrics(z,t@v.T)
    good=all(max(q['column_rms'])<=.10 and max(abs(np.array(q['projected_db'])))<=1 for q in [m1,m2])
    return dict(role='new conditional field simulation',seed=seed,B=b,input=kind,laps=laps,lanes=lanes,mode=mode,
        detune_rad_lap=detune,samples=samples,steps=steps,peak_limit_W=peak_limit,first=m1,cascade=m2,
        passes=bool(good),stages=[l1,l2],fresh_fj_mac=.5*(l1['fresh_fj_mac']+l2['fresh_fj_mac']),
        useful_MACs_layer=N*N*b,outputs_layer=N*b,pump_words_layer=N*N*b,distinct_W_entries=N*N,
        compute_packet_visits_layer=(N//lanes)*b,idler_encounters_layer=(N//lanes)*b*laps,
        useful_MACs_per_packet_visit=N*lanes,installed_SFG_guides_per_layer=N//lanes,
        useful_MAC_s_per_installed_guide=1.e9*N*lanes,pump_teeth=N*lanes,
        raw_first_order_centers=N*lanes+N-1,raw_pump_signal_pairs_per_visit=N*N*lanes)


def save(rows,settings):
    (HERE/'measurements.json').write_text(json.dumps(dict(seed=SEED,settings=settings,rows=rows),indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    settings=dict(N=N,pitch_GHz=25,packet_ps=T,column_rate_Hz=1.e9,brightness_photons=BRIGHT,
        status='Conditional dispersionless idler-only coherent feedback, finite rectangular packets, depleted three-wave interaction. No measured device.')
    rows=[trial(SEED,3,'IQ',16,md) for md in ('direct','feedback')]
    settings['pilot_finding']='Raw reversed-row versus calibrated pump comparison on the same dense IQ cascade.'
    save(rows,settings)
    print([(r['mode'],r['cascade']['rms'],r['fresh_fj_mac']) for r in rows],flush=True)
