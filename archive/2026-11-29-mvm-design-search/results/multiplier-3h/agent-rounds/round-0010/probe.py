"""Signed native-comb Bragg row projections with two-band spectral phase flips."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import hadamard

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
N = 16
SEED = 26112610
EU = 60000 * (6.62607015e-34 * 299792458 / 1.54e-6) * 1e12  # pJ per unit squared
EPI = 8.1923
KAPPA = np.pi / EPI
ETA_GUIDE = 10**(-1.696/10)
ETA_IO = 10**(-.5/10)
ETA_LINK = 10**(-.5/10)
ROW = np.arange(N)
HAD = hadamard(N)/np.sqrt(N)

def spec(a):
    return np.fft.fft(a, axis=-1)/a.shape[-1]

def wave(a):
    return np.fft.ifft(a, axis=-1)*a.shape[-1]

def power(a):
    return np.mean(abs(a)**2, axis=-1)

def norm(a):
    return float(np.linalg.norm(a))

def segments(cycles):
    if not cycles:
        return [1.]
    return [1/(4*cycles)] + [1/(2*cycles)]*(2*cycles-1) + [1/(4*cycles)]

def compile_row(w, length, contrast):
    norms = np.linalg.norm(w, axis=1)
    a = contrast/max(np.max(norms),1.e-12)
    theta = np.arcsin(a*norms)
    # kappa*sqrt(E_p E_q) = theta. No fresh reference reuse or input fitting.
    energy = theta/KAPPA
    p = np.zeros((N,length),complex)
    addresses = (ROW[:,None]-ROW[None,:])%length
    p[ROW[:,None],addresses] = np.sqrt(energy)[:,None]*w/np.maximum(norms[:,None],1.e-30)
    return a, wave(p), np.sqrt(energy)[:,None]

def rotate_loaded(s,i,p,q,dt,gamma,steps):
    # Equal carrier energy approximation, four distinct spatial/polarization bands.
    # Factor out the exactly shared 2*gamma*total phase for this segment.
    total = abs(s)**2+abs(i)**2+abs(p)**2+abs(q)**2
    def rate(v):
        s,i,p,q=v
        return 1j*np.stack((KAPPA*i*q*p.conj()-gamma*abs(s)**2*s,
                            KAPPA*s*p*q.conj()-gamma*abs(i)**2*i,
                            KAPPA*i*q*s.conj()-gamma*abs(p)**2*p,
                            KAPPA*s*p*i.conj()-gamma*abs(q)**2*q))
    v=np.stack((s,i,p,q))
    nz=max(1,int(np.ceil(steps*dt)))
    dz=dt/nz
    for _ in range(nz):
        u=rate(v)
        v1=rate(v+.5*dz*u)
        v2=rate(v+.5*dz*v1)
        v+=dz/6*(u+2*v1+2*v2+rate(v+dz*v2))
    return v*np.exp(2j*gamma*dt*total)

def layout(length,phase_error):
    f=np.fft.fftfreq(length)*length
    inv=np.exp(1j*(np.pi+phase_error))
    return (np.where((f>=0)&(f<N),1.,inv),
            np.where(f[None,:]==ROW[:,None],1.,inv))

def guide(x,p0,q0,cycles,leak_db,phase_error,kerr,steps):
    length=x.shape[-1]
    s=np.broadcast_to(wave(x)[:,None,:]*np.sqrt(EU*ETA_IO/N),
                      (len(x),N,length)).copy()
    i=np.zeros_like(s)
    p=np.broadcast_to(p0,s.shape).copy()
    q=np.broadcast_to(q0,s.shape).astype(complex).copy()
    ms,mi=layout(length,phase_error)
    eta=10**(-leak_db/20)
    invariant=0.
    for ix,dt in enumerate(segments(cycles)):
        if ix:
            s=wave(spec(s)*ms)*eta
            i=wave(spec(i)*mi)*eta
        before=(power(s)+power(i),power(p)+power(i),power(q)-power(i))
        s,i,p,q=rotate_loaded(s,i,p,q,dt,.5*KAPPA*kerr,steps)
        after=(power(s)+power(i),power(p)+power(i),power(q)-power(i))
        invariant=max(invariant,max(np.max(abs(t-b)) for t,b in zip(after,before)))
    idlers=-1j*spec(i)
    useful=idlers[:,ROW,ROW]
    allenergy=float(np.sum(abs(idlers)**2))
    diag=dict(idler_selected_fraction=float(np.sum(abs(useful)**2)/max(allenergy,1.e-30)),
              all_idler_pJ_per_column=float(allenergy*ETA_GUIDE/len(x)),
              max_edge_spectrum_fraction=float(np.sum(abs(idlers[...,length//2-3:length//2+4])**2)/max(allenergy,1.e-30)),
              invariant_abs_pJ=float(invariant),
              max_weight_depletion_fraction=float(np.max((power(p0)-power(p))/np.maximum(power(p0),1.e-30))),
              max_reference_sideband_fraction=float(np.max(1-abs(np.mean(q,axis=-1))**2/np.maximum(power(q),1.e-30))))
    return idlers*np.sqrt(ETA_GUIDE*ETA_IO/EU),diag

def amplify(signal,gain,rng,noise):
    # Band-limited two-stage phase-insensitive boost. Out-of-band light bypasses it.
    pre=signal[:,:N]
    gain_stage=min(np.sqrt(gain/ETA_LINK),100.)
    saturation=np.minimum(1.,1./np.maximum(EU*gain_stage*np.sum(abs(pre)**2,axis=1)+
                    N*EU/60000*1.58*(gain_stage-1),1.e-30))
    g=gain_stage*saturation
    spontaneous=1.58*np.maximum(g-1.,0)/60000
    amp=np.sqrt(g[:,None])*pre
    if noise:
        shape=amp.shape
        amp=amp+np.sqrt(spontaneous[:,None]/2)*(rng.standard_normal(shape)+1j*rng.standard_normal(shape))
    wall=EU*np.mean(np.maximum(g-1,0)*np.sum(abs(pre)**2,axis=1)+N*spontaneous)/.121
    return np.concatenate([amp,signal[:,N:]],axis=1),float(wall),float(min(saturation)),float(gain_stage)

def metrics(x,target):
    ideal=np.zeros_like(x)
    ideal[:,:N]=target
    dif=x-ideal
    ratio=np.vdot(ideal,x)/np.vdot(ideal,ideal)
    return dict(full_rms=norm(dif)/norm(ideal),
                worst_column_full_rms=float(np.max(np.linalg.norm(dif,axis=1)/np.linalg.norm(ideal,axis=1))),
                loaded_field_gain_db=float(20*np.log10(max(abs(ratio),1.e-30))),
                projected_phase_rad=float(np.angle(ratio)),
                outside_native_power_fraction=norm(x[:,N:])**2/max(norm(x)**2,1.e-30))

def layer(w,x,cfg,rng):
    length=x.shape[-1]
    a,p,q=compile_row(w,length,cfg['contrast'])
    if cfg.get('correct'):
        p=compensate(w,a,p,q,cfg)
    idl,d=guide(x,p,q,cfg['cycles'],cfg['mask_db'],cfg['phase_error'],cfg['kerr'],cfg['steps'])
    # A lossless row-port error exp(i*t*H) before a periodic wavelength router.
    t=cfg['mux_rad']
    bins=np.arange(length)
    idx=(np.rint(np.fft.fftfreq(length)*length).astype(int)%N)
    out=np.cos(t)*idl[:,idx,bins]+1j*np.sin(t)*np.einsum('fr,brf->bf',HAD[idx],idl)
    out[:,N:]*=10**(-25/20)
    gain=N/(a*a*ETA_GUIDE*ETA_IO**2*10**(-2*cfg['cycles']*cfg['mask_db']/10))
    first,rail1,sat1,stage=amplify(out,gain,rng,cfg['noise'])
    second,rail2,sat2,_=amplify(first*np.sqrt(ETA_LINK),gain,rng,cfg['noise'])
    we=power(p)
    re=abs(q[:,0])**2
    d.update(requested_total_gain_db=float(10*np.log10(gain)),per_amplifier_gain_db=float(10*np.log10(stage)),
             minimum_saturation_power_factor=min(sat1,sat2),weight_wall_pJ=float(we.sum()/.25),
             reference_wall_pJ=float(re.sum()/.25),amplifier1_wall_pJ=rail1,amplifier2_wall_pJ=rail2,
             max_mean_40ps_drive_mW=float(max(we+re)/.04),
             max_instantaneous_two_drive_mW=float(np.max(abs(p)**2+re[:,None])/.04))
    return second,d

def experiment(seed,b,kind,cfg):
    rng=np.random.default_rng(seed)
    w,v=rng.normal(size=(2,N,N))/np.sqrt(N)
    x=rng.uniform(-1,1,(3,N))
    if kind=='IQ':
        x=(x+1j*rng.uniform(-1,1,(3,N)))/np.sqrt(2)
    if kind=='null':
        x-=((x@w[0])/(w[0]@w[0]))[:,None]*w[0]
        x/=np.max(abs(x),axis=1)[:,None]
    if kind=='crest':
        def fix():
            basis=np.linalg.qr(np.column_stack([np.ones(N),rng.normal(size=(N,N-1))]))[0]
            u=np.linalg.qr(rng.normal(size=(N-1,N-1)))[0]
            return np.outer(basis[:,0],basis[:,0])+basis[:,1:]@u@basis[:,1:].T
        w,v=fix(),fix()
        x[0]=1
    x=x[:b]
    field=np.zeros((b,cfg['length']),complex)
    field[:,:N]=x
    y,d1=layer(w,field,cfg,rng)
    z,d2=layer(v,y,cfg,rng)
    tar=x@w.T
    def fj(key):return 500*(d1[key]+d2[key])/N**2
    rails={key:fj(key) for key in ['weight_wall_pJ','reference_wall_pJ','amplifier1_wall_pJ','amplifier2_wall_pJ']}
    rails.update(incoming_weight=1.,real_weight_drive=1.,phase_clock=5000/N**2)
    if cfg.get('correct'):rails['imag_weight_drive']=1.
    return dict(family='segmented native-grid Bragg row',case=kind,seed=seed,B=b,R=N,K=N,settings=cfg,
                useful_MACs_per_layer=N*N*b,distinct_weights_per_layer=N*N,cold_weight_loads_per_layer=N*N*b,
                native_outputs_per_layer=N*b,guide_visits_per_layer=N*b,
                nonlinear_sections_traversed_per_layer=N*b*len(segments(cfg['cycles'])),
                first=metrics(y,tar),cascade=metrics(z,tar@v.T),first_layer=d1,second_layer=d2,
                first_row_absolute_rms=float(np.sqrt(np.mean(abs(y[:,0]-tar[:,0])**2))),
                fresh_fj_per_useful_MAC=sum(rails.values()),average_per_layer_rails_fj_MAC=rails)

def controls():
    path='results/native-width-comparison/round-001/scaling.json'
    s=next(i for i in json.loads((ROOT/path).read_text())['widths'] if i['width']==N)
    rows=[]
    for name,k,res in [('serial repeated Hankel FWM','serial_fwm_balanced',s['serial_fwm_balanced']['resources']),
                       ('grouped circular SFG','sfg_grouped',s['sfg_grouped_resources'])]:
        a=s[k] if k.startswith('serial') else s[k]['1']
        for b in (1,3):
            rows.append(dict(family=name,evidence='archived analytical pump and gain estimate',source=path,
                R=N,K=N,B=b,useful_MACs_per_layer=N*N*b,native_outputs_per_layer=N*b,
                guide_visits_per_layer=res['total_guide_visits']*b,fresh_partial_fj_MAC=a['electrical_fj_mac'],
                budget=a,resources=res,verified_dense_loaded_cascade_RMS=None))
    return rows

SETTINGS=dict(seed=SEED,width=N,native_pitch_GHz=25,packet_ps=40,vector_rate_GHz=1,
    native_unit_photons=60000,Epi2_pJ=EPI,kappa_per_pJ=KAPPA,guide_loss_dB=1.696,
    note='Conditional single-period Fourier mode processor and depleted four-envelope simulation. No measured hardware.')
def save(rows):
    groups={}
    for tag in sorted({r.get('tag','') for r in rows if 'tag' in r}):
        rr=[r for r in rows if r.get('tag')==tag]
        def span(values):return np.quantile(values,[0,.5,1]).tolist()
        groups[tag]=dict(rows=len(rr),cascade_min_median_max=span([r['cascade']['full_rms'] for r in rr]),
            first_min_median_max=span([r['first']['full_rms'] for r in rr]),
            energy_min_median_max=span([r['fresh_fj_per_useful_MAC'] for r in rr]),
            passing=sum(all(m['worst_column_full_rms']<=.10 and abs(m['loaded_field_gain_db'])<=1
                    for m in [r['first'],r['cascade']]) for r in rr))
    (HERE/'measurements.json').write_text(json.dumps(dict(seed=SEED,settings=SETTINGS,summary=groups,rows=rows),indent=1,allow_nan=False)+'\n')

BASE=dict(cycles=1,mask_db=.15,phase_error=0.,kerr=0.,contrast=.65,mux_rad=.015,
          noise=True,length=128,steps=16,correct=False)
def run():
    rows=controls()
    for tag,kw in [('bare',dict(cycles=0)),('echo',dict(cycles=1)),('twice',dict(cycles=2))]:
        r=experiment(SEED,3,'signed',BASE|kw)
        r['tag']=tag
        rows.append(r)
        save(rows)
        print(tag,r['cascade']['full_rms'],r['fresh_fj_per_useful_MAC'],flush=True)
if __name__=='__main__':
    run()
