"""A compact stationary bank using orthogonal native comb modes concentrated within the aperture."""
from dataclasses import asdict,replace
from types import SimpleNamespace
import math
import numpy as np
from stationary_opa import HERE,RestoredBank,OPA,Chain,setup,audit,pair_code
from edge_code import native_basis
from banked_star import make_w
from residence import charge

def measure(c,geo,o,ch,d,edge,seed,calls,*,fit=0,fresh=False,kind='dense',engine=RestoredBank,probe='random',weight_life=96):
    c=dict(c,reads=1 if fresh else weight_life,u_ret=0. if fresh else c['u_ret'])
    h,F=c['banks'],c['native_lines'];n=h*d
    B,proof=native_basis(SimpleNamespace(k=F,hermitian=o.scheme=='real-quadrature',T=1000/c['pitch'],
                          logical_to_teeth=pair_code(F,o.pair_phase)),d,edge,c.get('native_rotation'))
    mat=np.kron(np.eye(h),B);o=replace(o,fit_depletion=o.fit_depletion*d/F)
    sa=audit(geo,o,ch)
    if not sa['positive_synchronous_pump_storage']:raise ValueError('Restoring pump cannot return in one issue period.')
    gate=(geo['sum_gate_on_ps_per_vector']+2*c.get('restorer_read_margin_ps',0.)*h)/50
    weights=np.random.default_rng(seed+14333);data=np.random.default_rng(seed+35597);rng=np.random.default_rng(seed+9833)
    prior=[None,None];W=[None,None];means=[None,None];returns=[None,None];rec=[[],[]];fit_log=[[],[]]
    challenge=np.random.default_rng(seed+61777);empirical=[[],[]];xs=[];peak=[[],[]];targets=[[],[]]
    if probe=='complete-basis':
        if calls!=n:raise ValueError('The power-matched orthogonal basis must be complete.')
        basis_inputs=np.linalg.qr(challenge.normal(size=(n,n)))[0]*np.sqrt(n)
    if probe in ('legal-focus','operator-focus'):
        init=challenge.choice([-1.,1.],n)
        code=(pair_code(F,o.pair_phase) if o.scheme=='real-quadrature' else np.eye(F))@B
        def location(t):
            response=np.exp(2j*np.pi*(np.arange(F)-(F-1)/2)*t)@code
            return np.where(response.real>=0,1.,-1.)
        focus=[init,np.concatenate([location(c.get('focus_fraction',.321+j*.013)) for j in range(h)]),
                     np.concatenate([location(1-c['focus_fraction'] if 'focus_fraction' in c else .673-j*.048) for j in range(h)])]
        if probe=='operator-focus':
            # A norm-one real orthogonal matrix can place the entire vector
            # into the native evaluation functional of one occupied rail.
            t=c.get('focus_fraction',.411)
            response=(np.exp(2j*np.pi*(np.arange(F)-(F-1)/2)*t)@code).real
            hard=np.zeros(n);hard[:d]=response*np.sqrt(n)/np.linalg.norm(response)
            focus=[init,hard,init.copy()]
        def refl(a,b):
            v=a-b;return np.eye(len(a))-2*np.outer(v,v)/max(1.,v@v)
    def program(w,j):
        corrected=w.copy();physical=mat@corrected@mat.T
        if fit:
            # Offline fixed probes per W. Each rail gets one real amplitude
            # correction. The photonic operating pump is a separate object.
            offline=dict(c,noise=False,source_vacuum=False)
            cal=engine(offline,physical,seed+857*j,o=o,ch=ch)
            rr=np.random.default_rng(seed+7723+j);X=rr.uniform(-np.sqrt(3),np.sqrt(3),(fit,n))
            ref=cal.encode((X@w.T)@mat.T);y=cal.encode(X@mat.T);raw,_,_=cal.flow(y,None,None,rr,True)
            # The probe train samples the loaded steady restoring pump.
            state=np.zeros((fit,h))
            for _ in range(5):y,clean,state,*_=cal.amplifier(raw,state,rr)
            coeff=np.sum((ref*clean.conj()).real,axis=(0,2))/np.maximum(1e-20,np.sum(abs(clean)**2,axis=(0,2)))
            physical=np.repeat(np.clip(coeff,.7,1.3)*10**(.16/20),F)[:,None]*physical
            corrected=(np.repeat(np.clip(coeff,.7,1.3)*10**(.16/20),d)[:,None]*corrected)
        for step in range(c.get('code_fit_steps',0)):
            off=dict(c,noise=False,source_vacuum=False,ret_phase=0.,lap_phase=0.,facet_jitter=0.)
            quiet=replace(o,reference_phase_rad=0.,phase_noise_rad=0.)
            cal=engine(off,physical,seed+857*j,o=quiet,ch=ch);rr=np.random.default_rng(77527+47*j+859*step)
            count=min(n,c.get('code_fit_inputs',64));batch=4
            if count%batch:raise ValueError('Dense calibration requires complete four-input groups.')
            X=np.linalg.qr(rr.normal(size=(n,count)))[0].T*np.sqrt(n)
            ref=X@w.T*10**(c.get('code_fit_target_db',.14)/20)
            train=cal.encode(rr.uniform(-np.sqrt(3),np.sqrt(3),(batch,n))@mat.T)
            _,mu,_=cal.flow(train,None,None,rr,True);old=None;ys=[]
            for start in range(0,count,batch):
                inp=cal.encode(X[start:start+batch]@mat.T);raw,back,_=cal.flow(inp,old,mu,rr,False)
                if not fresh:old=back
                y,clean,*_=cal.amplifier(raw,None,rr);ys.append((cal.decode(clean)@mat).real)
            delta=(ref-np.concatenate(ys)).T@X/n
            rel=np.linalg.norm(delta)/max(1e-18,np.linalg.norm(w));strength=min(.92,.3/max(1e-18,rel))
            corrected=corrected+strength*delta;physical=mat@corrected@mat.T
            fit_log[j].append(dict(step=step,probes=count,relative_update=rel,step_scale=strength))
        obj=engine(c,physical,seed+857*j,o=o,ch=ch)
        prev=prior[j]
        if prev:
            obj.gain_cell=prev.gain_cell;obj.carry=getattr(prev,'carry',None)
        train=obj.encode(data.uniform(-np.sqrt(3),np.sqrt(3),(4,n))@mat.T)
        _,mu,_=obj.flow(train,None,None,rng,True);obj.lock_external_return(mu)
        return obj,mu
    for it in range(calls):
        for j in range(2):
            if it%weight_life==0 or fresh:
                W[j]=refl(focus[j],focus[j+1]) if probe in ('legal-focus','operator-focus') else make_w(weights,n,kind)
                prior[j],means[j]=program(W[j],j);returns[j]=None
        if probe in ('legal-focus','operator-focus'):truth=init[None,:]
        elif probe=='complete-basis':truth=basis_inputs[it:it+1]
        else:truth=data.uniform(-np.sqrt(3),np.sqrt(3),(1,n))*c.get('input_amplitude',1.)
        if probe!='random':xs.append(truth[0].copy())
        field=prior[0].encode(truth@mat.T)
        for j,sim in enumerate(prior):
            local=sim.encode(((sim.decode(field)@mat).conj()@W[j].T)@mat.T);truth=truth@W[j].T;target=sim.encode(truth@mat.T)
            raw,rr,st=sim.flow(field,returns[j],means[j],rng);returns[j]=None if fresh else rr
            field,clean,_,pump,ase,spill=sim.amplifier(raw,None,rng)
            g=20*math.log10(max(1e-15,abs(np.vdot(local,clean))/max(1e-18,np.vdot(local,local).real)))
            delta=field-target;den=np.vdot(target,target).real
            rec[j].append([den,np.vdot(delta,delta).real,np.sum(abs(delta[...,sim.sl])**2),g,pump+ase,st['pump'],charge(sim.gain_cell,it)+ase])
            if probe!='random':
                empirical[j].append((sim.decode(field)@mat)[0])
                targets[j].append(truth[0].copy())
                peak[j].append(float(np.max(abs(target[...,sim.sl])**2)/np.mean(abs(target[...,sim.sl])**2)))
    rate=1000/c['issue_ps'];out=[]
    for j,rr in enumerate(rec):
        den,full,inside,gain,eg,p,chronological=np.array(rr).T
        cold=np.arange(calls)%weight_life==0
        pump=p.mean() if fresh else (p[cold].mean()+(weight_life-1)*p[~cold].mean())/weight_life
        pj=pump+eg.mean()+gate
        out.append(dict(whole_record_rms=math.sqrt(full.sum()/den.sum()),native_window_rms=math.sqrt(inside.sum()/den.sum()),
                min_local_gain_db=gain.min(),p05_local_gain_db=np.quantile(gain,.05),weight_pump_pj=pump,restoration_pj=eg.mean(),
                gate_pj=gate,total_pj_vector=pj,with_1V_gates_fj=pj*1000/n**2,all_other_power_headroom_mw=(.01*n*n-pj)*rate,
                chronological_restoring_pj=chronological.mean(),finite_run_with_1V_gates_fj=(p.mean()+chronological.mean()+gate)*1000/n**2))
        if probe!='random':
            out[-1]['largest_ideal_output_peak_over_average_in_word']=max(peak[j])
        if probe=='complete-basis':
            X=np.asarray(xs);Y=np.asarray(empirical[j]);T=np.asarray(targets[j])
            M=X.T@Y/n;ideal=X.T@T/n
            out[-1].update(empirical_real_largest_singular_error=float(np.linalg.norm(M.real-ideal,2)),
                           empirical_complex_relative_frobenius=float(np.linalg.norm(M-ideal)/np.linalg.norm(ideal)),
                           empirical_real_minimum_singular_value=float(np.linalg.svd(M.real,compute_uv=False)[-1]))
    return dict(n=n,native_spatial_modes=h,physical_signal_teeth_per_mode=F,active_pump_teeth=2*F-1+2*c['fit_guard'],logical_coordinates_per_mode=d,
             native_basis=proof,weak_program_checks=[getattr(s,'walk_audit',[]) for s in prior],
             weak_orthonormal_chart=True,probe=probe,config=c,opa=asdict(o),chain=asdict(ch) if ch else None,device_seed=seed,
             calls=calls,distinct_matrices_per_stage=calls if fresh else math.ceil(calls/weight_life),digital_model_probes_per_matrix=fit+c.get('code_fit_steps',0)*min(n,c.get('code_fit_inputs',64)),
             logical_matrix_predistortion=fit_log,
             useful_MAC_per_physical_matrix_transit=d*d/F,physical_DFG_sites=geo['physical_guides'],restorer_sites=h,
             occupied_optical_mm2=sa['occupied_optical_mm2'],rate_gvec_s=rate,actual_TOPS=2*n*n*rate/1000,
             max_physical_AWGR=geo['maximum_physical_AWGR_radix'],layout=sa,physical_base_geometry=geo,layers=out)
