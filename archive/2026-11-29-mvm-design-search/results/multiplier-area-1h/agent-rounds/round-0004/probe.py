"""Two spatial Bragg guides peel off and write one singular mode per lap."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh

N = 64
seed = 14704
rng = np.random.default_rng(seed)
W = rng.normal(size=(2,N,N))/np.sqrt(N)
X = (rng.normal(size=(N,8))+1j*rng.normal(size=(N,8)))/np.sqrt(2)
m = np.arange(1-N,N)
indices = np.arange(N)[None,:]-m[:,None]
valid = (indices>=0)&(indices<N)
center = N+N-1
rows = []
area = {"two_5mm_guides":2.5,"four_MZI_selectors":4.0,"four_triplexers":1.4,
        "one_bus_filter":0.75,"two_carrier_trims":0.12,"one_gain_die":0.75,
        "monitor_and_dumps":1.5,"two_200ps_returns":2*(0.015*(0.299792458*200/2.2-5)+np.pi*.25**2)}
area["access_clearance"] = .30*sum(area.values())
total_area = sum(area.values())

def scatter(mask,angle,d,state,bus,echo):
    """exp(-i H) on 64 native and 127 displaced-idler modes, length normalized."""
    if d is None:
        a = mask@state
        return (state+mask[:,None]*((np.cos(angle)-1)*a-1j*np.sin(angle)*bus),
                np.cos(angle)*bus-1j*np.sin(angle)*a,0.)
    C = angle*mask[indices.clip(0,N-1)]*valid
    H = np.block([[np.zeros((N,N)),C.T],[C,np.diag(d*m)]])
    lam,V = eigh(H,driver="evd")
    z = V[:N].T@state + V[center,:,None]*bus
    if echo:
        half=np.exp(-0.5j*lam)[:,None]
        mid=V@(half*z)
        mid[N:]*=-1
        f=V@(half.conj()*(V.T@mid))
        f[N:]*=-1
    else:
        f=V@(np.exp(-1j*lam)[:,None]*z)
    leak = np.sum(abs(f[N:])**2)-np.sum(abs(f[center])**2)
    return f[:N],f[center],float(leak)

def stage(W,x,d,lap_db,inline,noise,echo):
    # Fields are in units of sqrt(60000 photons) per unit coordinate.
    amp_rng=np.random.default_rng(next(amp_seeds)) if noise else None
    def ase(shape,G):
        return (amp_rng.normal(size=shape)+1j*amp_rng.normal(size=shape))*np.sqrt(
            1.58*(G-1)/2/60000) if noise else 0.
    photon_pj=6.62607015e-34*299792458/1.54e-6*1e12
    energy=lambda z: float(np.sum(abs(z)**2)/x.shape[1]*60000*photon_pj)
    inline_pj=0.
    end_db=0 if lap_db==0 else .4
    gain=10**(lap_db/10)

    U,s,Vh = np.linalg.svd(W,full_matrices=False)
    a=x.copy()
    b=np.zeros_like(x,dtype=complex)
    zero=np.zeros(x.shape[1])
    leak=0.
    angles=np.arcsin(np.minimum(1,s/s[0]))
    for v,u,angle in zip(Vh,U.T,angles):
        a,bus,reject=scatter(v,angle,d,a,zero,echo)
        b,unused,write_leak=scatter(-u,np.pi/2,d,b,bus,echo)
        leak+=reject+write_leak
        if inline:
            # Net deterministic lap amplitude is one on both native rails.
            inline_pj+=(energy(a)+energy(b))*(1-1/gain)
            a+=ase(a.shape,gain)
            b+=ase(b.shape,gain)
    # Every contribution traverses one rail per lap plus the other guide
    # on its transfer lap. Symmetric loss commutes with the linear maps.
    loss_db=(0 if inline else N*lap_db) + end_db
    raw=b*10**(-loss_db/20)
    amp=min(30,loss_db+20*np.log10(s[0])+(.15 if echo else 0))
    y=raw*10**(amp/20)
    terminal_added_pj=energy(y)-energy(raw)
    y+=ase(y.shape,10**(amp/10))
    target=W@x
    proj=lambda z: np.real(np.sum(target.conj()*z,axis=0))/np.sum(abs(target)**2,axis=0)
    kappa=2*437*(-np.expm1(-18.4*.005))/18.4
    pj_each_source=40*(sum(angles)+N*np.pi/2)/kappa
    return y,dict(min_projected_raw_field=float(min(proj(raw))),min_projected_loaded_field=float(min(proj(y))),
            restoration_db=amp, inline_db_each_rail_each_lap=(lap_db if inline else 0),
            input_pj=energy(x), native_output_pj=energy(y),
            incremental_amplifier_wall_fj_mac=(inline_pj+terminal_added_pj)*1000/.20/N**2,
            projected_loaded_each=proj(y).tolist(), discarded_offcenter_energy_over_incident=leak/np.sum(abs(x)**2),
            fresh_weight_pj=pj_each_source,fresh_reference_pj=pj_each_source,
            wall_pump_only_fj_mac=2*pj_each_source*1000/.25/N**2)

def measure(d,loss,w,x,label,inline=False,noise=False,echo=False):
    y=x
    stages=[]
    for mat in w:
        y,stats=stage(mat,y,d,loss,inline,noise,echo)
        stages.append(stats)
    target=w[1]@w[0]@x
    for B in sorted({1,x.shape[1]}):
        f,t=y[:,:B],target[:,:B]
        ledger=dict(area)
        if inline:
            ledger["two_inline_gain_dies"]=1.50
            ledger["access_clearance"]+=.45
        coefficient=np.vdot(t,f)/np.vdot(t,t)
        rows.append(dict(layout="two folded Bragg singular-mode rails"+(" with two inline dies" if inline else ""),case=label,B=B,
            fitted_complex_gain=[float(coefficient.real),float(coefficient.imag)],
            shape_rms_after_one_scalar=float(np.linalg.norm(f/coefficient-t)/np.linalg.norm(t)),
            inline_gain=inline,ase_enabled=noise, opposite_mismatch_halves=echo,
            useful_MAC_per_stage=N*N*B,detuning_rad_per_offset=d,lap_power_loss_db=loss,
            rms=np.linalg.norm(f-t)/np.linalg.norm(t),rms_I=np.linalg.norm((f-t).real)/np.linalg.norm(t.real),
            rms_Q=np.linalg.norm((f-t).imag)/np.linalg.norm(t.imag),stage_stats_all_columns=stages,
            area_mm2=sum(ledger.values()),area_kind="lower_bound",area_ledger_mm2=ledger,
            physical_scope="Prepared ports to amplified native comb. Ideal selector and dispersion engineering, phase locking and extra guard storage unverified."))

amp_seeds=iter(range(19021,20000))
for d,loss,label in [(None,0,"single bus algebra"),(0,.55,"broadband guides"),(2*np.pi,.55,"one full mismatch cycle per adjacent idler"),(8*np.pi,.55,"four mismatch cycles")]:
    measure(d,loss,W,X,label)
for d,label in [(2*np.pi*.08339,"0.2 group-index difference"),(2*np.pi,"one cycle"),(8*np.pi,"four cycles"),(None,"isolated mode")]:
    measure(d,.55,W,X,label+" with distributed restoration",True,True)
for d in (.08339*2*np.pi,4*np.pi,8*np.pi):
    measure(d,.55,W,X,"two opposite-dispersion half guides",True,True,True)
for pair in range(4):
    fresh=rng.normal(size=(2,N,N))/np.sqrt(N)
    col=(rng.normal(size=(N,1))+1j*rng.normal(size=(N,1)))/np.sqrt(2)
    measure(8*np.pi,.55,fresh,col,"fresh W,V and column "+str(pair+1),True,True)
    measure(8*np.pi,.55,fresh,col,"fresh echo W,V and column "+str(pair+1),True,True,True)
def packet_stage(w,x,samples,slices,cycles,periodic):
    # Integer time shifts of the idler solve group delay exactly on this grid.
    # Input and both pump envelopes have common velocity and a 40 ps flat gate.
    # Every slice has a half shift, exact local Bragg rotation, then half shift.
    basis=np.exp(2j*np.pi*np.arange(samples)[:,None]*np.arange(N)/samples)
    t=slice(2*samples,3*samples)
    shift=cycles*samples//(4*slices)
    assert shift*4*slices==cycles*samples
    def propagate(rail,mask,theta,b0):
        q=(basis.conj()@mask)*theta/(2*slices)
        c=np.cos(abs(q))[:,None]
        rot=(-1j*np.sinc(abs(q)/np.pi)*q)[:,None]
        bus=np.zeros((5*samples,x.shape[1]),dtype=complex)
        bus[t]=b0
        if periodic:
            wrapped=bus[t].copy()
            for direction in (1,-1):
                for _ in range(slices):
                    wrapped=np.roll(wrapped,shift*direction,axis=0)
                    rail,wrapped=c*rail-rot.conj()*wrapped,rot*rail+c*wrapped
                    wrapped=np.roll(wrapped,shift*direction,axis=0)
            bus[t]=wrapped
        offset=0
        for direction in (() if periodic else (1,-1)):
            for _ in range(slices):
                offset+=shift*direction
                active=slice(2*samples-offset,3*samples-offset)
                rail,bus[active]=c*rail-rot.conj()*bus[active],rot*rail+c*bus[active]
                offset+=shift*direction
        selected=np.mean(bus[t],axis=0)
        rejected=np.sum(abs(bus)**2)/samples-np.sum(abs(selected)**2)
        return rail,selected,float(rejected)
    U,s,Vh=np.linalg.svd(w,full_matrices=False)
    a=basis@x
    b=np.zeros_like(a)
    zero=np.zeros(x.shape[1])
    leakage=0.
    unit_pj=60000*6.62607015e-34*299792458/1.54e-6*1e12
    inline_added_pj=0.
    for v,u,angle in zip(Vh,U.T,np.arcsin(np.minimum(1,s/s[0]))):
        a,bus,spill=propagate(a,v,angle,zero)
        b,unused,write_spill=propagate(b,-u,np.pi/2,bus)
        leakage+=spill+write_spill
        inline_added_pj+=(np.sum(abs(a)**2)+np.sum(abs(b)**2))/samples/x.shape[1]*unit_pj*(1-10**(-.55/10))
    native=basis.conj().T@b/samples
    off_native=np.linalg.norm(b-basis@native)**2/samples/np.linalg.norm(x)**2
    factor=10**(.15/20)*s[0]
    y=native*factor
    target=w@x
    projection=np.real(np.sum(target.conj()*y,axis=0))/np.sum(abs(target)**2,axis=0)
    pump_each_pj=40*(np.arcsin(np.minimum(1,s/s[0])).sum()+N*np.pi/2)/(2*437*(-np.expm1(-18.4*.005))/18.4)
    output_pj=np.sum(abs(y)**2)*unit_pj/x.shape[1]
    terminal_db=20*np.log10(factor)+.4
    terminal_added_pj=output_pj*(1-10**(-terminal_db/10))
    return y,dict(fresh_weight_pj=pump_each_pj,fresh_reference_pj=pump_each_pj,
        wall_pump_only_fj_mac=2*pump_each_pj*1000/.25/N**2,
        incremental_amplifier_wall_fj_mac=(inline_added_pj+terminal_added_pj)*1000/.20/N**2,
        native_output_pj=output_pj,input_pj=np.sum(abs(x)**2)*unit_pj/x.shape[1],
        min_projected_field_immediately_before_terminal=min(projection)*10**(-terminal_db/20),
        min_projected_loaded_field=min(projection),projected_loaded_each=projection.tolist(),
        off_native_output_energy_over_input=off_native,unselected_idler_energy_over_input=leakage/np.linalg.norm(x)**2,
        inline_db_per_lap=.55,terminal_gain_db=20*np.log10(factor)+.4)
grids=[(256,32,2),(512,64,2),(512,64,4),(512,256,2),(1024,512,2),(512,512,4),(1024,1024,4)]
for samples,slices,cycles,periodic in [(*g,False) for g in grids]+[(512,512,4,True)]:
    incident=np.column_stack([X[:,:3],X[:,0].real])
    y=incident
    stats=[]
    for w in W:
        y,record=packet_stage(w,y,samples,slices,cycles,periodic)
        stats.append(record)
    for columns in ([0],[0,1,2],[3]):
        B=len(columns)
        t=(W[1]@W[0]@incident)[:,columns]
        f=y[:,columns]
        fit=np.vdot(t,f)/np.vdot(t,t)
        ledger=dict(area,two_inline_gain_dies=1.5)
        ledger["access_clearance"]+=.45
        rows.append(dict(case=("wrapped 40 ps window" if periodic else "isolated 40 ps packet")+", opposite mismatch halves",layout="two folded Bragg singular-mode rails with two inline dies",
            B=B,useful_MAC_per_stage=N*N*B,detuning_rad_per_offset=cycles*2*np.pi,
            input_kind="signed real" if columns==[3] else "complex circular",
            rms_best_complex_scalar=np.linalg.norm(f*np.vdot(f,t)/np.vdot(f,f)-t)/np.linalg.norm(t),
            rms_after_normalizing_projection=np.linalg.norm(f/fit-t)/np.linalg.norm(t),
            mean_projected_cascade_field=float(fit.real),samples_per_40ps=samples,slices_per_half=slices,stage_stats_all_columns=stats,
            rms=np.linalg.norm(f-t)/np.linalg.norm(t),rms_I=np.linalg.norm((f-t).real)/np.linalg.norm(t.real),
            Q_error_over_total_target=np.linalg.norm((f-t).imag)/np.linalg.norm(t),area_mm2=sum(ledger.values()),
            area_kind="lower_bound",area_ledger_mm2=ledger,physical_scope="Same two-inline-die lower bound. Uniform 40 ps pumps, noiseless restored native rails, ideal central flat temporal-mode selector and native projection at stage boundary."))
out=dict(settings=dict(seed=seed,N=N,pitch_GHz=25,window_ps=40,loop_ps=200,signal="iid complex circular, independent columns",weights="two iid signed real normal / sqrt(N)",subspace="all first-order displaced idlers; native hard truncated; undepleted references, no parasitic Kerr or adjacent bands"),rows=rows)
out["settings"].update(ase_seed_sequence_start=19021,pump_efficiency=.25,added_light_efficiency=.20,
    photons_per_unit_coordinate=60000,spontaneous_emission_factor=1.58,gamma_per_W_m=437,
    guide_length_mm=5,guide_loss_db_per_cm=.8,terminal_amplifier_cap_db=30,echo_trim_db=.15,
    same_W_policy="External coefficient reuse only; all optical weight and reference pulses fresh on every column",
    packet_input_columns="complex X columns 0,1,2 then signed real part of column 0. Per-stage arrays follow this order.",
    limitations_and_count_laws="round-notes.md")
area_ref="results/multiplier-3h/post-window-width/"
out["comparisons_64_at_25_GHz"]=[
    dict(layout="eight branch Fourier resident",area_mm2=195.4034,area_kind="assembly",ledger=area_ref+"fourier64-footprint.json",physical_scope="full nominal optical stage including gain dies",GMAC_s_mm2=4096/195.4034,rms=.0982,min_gain_db=.006),
    dict(layout="two branch Fourier resident",area_mm2=77.5383,area_kind="assembly",ledger=area_ref+"fourier64-two-branch-footprint.json, nominal",physical_scope="full nominal optical stage including local weight storage",GMAC_s_mm2=1638.4/77.5383,rms=.2146,min_gain_db=-.163),
    dict(layout="two branch Fourier fresh",area_mm2=51.2856,area_kind="assembly",ledger=area_ref+"fourier64-two-branch-footprint.json, nominal_with_masks_supplied_on_every_visit",physical_scope="full nominal optical stage without weight storage",GMAC_s_mm2=1638.4/51.2856,rms=.2036,min_gain_db=-.082),
    dict(layout="serial repeated-Hankel FWM",area_mm2=None,area_kind="unknown",ledger="results/native-width-comparison/round-001/scaling.json, widths[width=64].serial_fwm_balanced has no physical area ledger",physical_scope="one folded compute core; assembly unpriced",visits=34,pump_and_restoration_fj_mac=172.139,noise_only_field_rms=.06662)]
Path("measurements.json").write_text(json.dumps(out,indent=2))
