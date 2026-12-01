"""Event-scheduled, field-resolved storage of both QND programs on distinct X.
Absolute slot time, finite guide travel, physical pump heads, optical pump
injection and restored data/accumulator delays all enter the pJ ledger.
"""
from collections import defaultdict
from math import ceil,pi,sqrt
import numpy as np
from qnd_full import compile,order
from qnd_pair import ETA_A,ETA_B,UB,EU
from residue_time import data
from bs_modes import relative,record


def events(cols,n,K,H,schedule):
    ks=np.concatenate([order(n,'symmetric_dispersed',c) for c in range(K)]);t=0
    if schedule=='single':
        for v in range(cols):
            for k in ks:yield t,v,k;t+=H
    elif schedule=='phase':
        for k in ks:
            for v in range(cols):yield t+v,v,k
            t+=max(H,cols)
    else:
        for b in range(0,cols,H):
            actual=min(cols-b,H)
            for k in ks:
                for h in range(actual):yield t+h,b+h,k
                t+=H


def target(n,cols,life):
    rg=np.random.default_rng(472+n);allw=[];allv=[];x=[]
    for i in range(cols):
        case='ones' if life>1 or i==cols-1 else 'dense'
        w,v,_=data(n,n,1,case,seed=217 if life>1 else 380+i)
        allw.append(w);allv.append(v)
        q=rg.normal(size=n)+1j*rg.normal(size=n) if i<cols-1 else np.ones(n)
        q/=max(1.,max(abs(q)),max(abs(w@q)),max(abs(v@w@q)));x.append(q)
    return allw,allv,np.array(x)


def stage(Ws,X,K,g,G,life,schedule,policy,loss_ns,aperture,H=8,coupler=None):
    cols,n=X.shape;m=Ws[0].shape[0];ids=np.arange(cols)//life;program={i:compile(Ws[np.flatnonzero(ids==i)[0]]) for i in set(ids)};z0=program[0];D=z0['D']
    raww={i:q['weights']/(g*sqrt(G*ETA_A*ETA_B*K)) for i,q in program.items()};pp={i:np.mean(abs(q)**2,axis=1) for i,q in raww.items()};uData=X*sqrt(UB*ETA_A)
    A=np.fft.ifft(uData[:,None,:]*z0['phase'][None,:,:],n=D,axis=2)*D;mag=abs(A);aph=np.divide(np.conj(A),mag,out=np.zeros_like(A),where=mag>1e-13)
    co=np.cos(sqrt(2)*g*mag/sqrt(K));sn=np.sin(sqrt(2)*g*mag/sqrt(K));dose=g*g*n*np.sum(abs(uData)**2,axis=1);corr=dose/(-np.expm1(-dose))
    B=np.zeros((cols,D));last=np.full(cols,-1);heads=defaultdict(list);starts=top=total_cold=ret_loss=amp=0.;peak=holds=0.;ct=0;reuses=0;iv=0.;outside=0.;minimum_mode=1.;max_data_gap=0.;last_slot=0
    for slot,v,k in events(cols,n,K,H,schedule):
        i=int(ids[v]);p0=raww[i][k];e0=pp[i][k];total_cold+=2*e0
        if last[v]>=0:
            gap=slot-last[v];assert gap>=H;max_data_gap=max(max_data_gap,gap);dl=.2+.3/sqrt(K)+loss_ns*max(0,(gap-H)*.04)
            tau=10**(-dl/10);amp+=(1-tau)*(EU*np.sum(abs(X[v])**2)+np.mean(B[v]**2))/.121
        last[v]=slot;key=(i,int(k));pool=heads[key];eligible=[t for t,(prev,old) in enumerate(pool) if slot-prev>=H]
        if policy=='fresh' or not eligible:
            p=p0.copy();starts+=2*e0;hi=len(pool)
        else:
            hi=max(eligible,key=lambda h:pool[h][0]);prev,old=pool[hi];delta=(slot-prev)*.04
            holds=max(holds,delta);reuses+=1;db=.8+.3/sqrt(K)+loss_ns*max(0,delta-H*.04);R=.99*10**(-db/10)
            if aperture:
                sp=np.fft.fft(old);ww=np.fft.fftfreq(D)*D;sp[(ww<2-n-1e-8)|(ww>m+1e-8)]=0;old=np.fft.ifft(sp)
            proj=np.vdot(p0,old)/np.vdot(p0,p0);match=proj if policy in ('oracle','matched') else 1.
            if policy=='matched':old=proj*p0
            theta=1-R if coupler is None else coupler
            retamp=sqrt(R*(1-theta));J=(1-retamp*match)/sqrt(theta);top+=2*abs(J)**2*e0;p=retamp*old+sqrt(theta)*J*p0
            minimum_mode=min(minimum_mode,abs(proj)**2);ret_loss+=2*(1-R)*np.mean(abs(old)**2)
        b0=B[v].copy();C=np.real(p*np.conj(aph[v,k]));s=sn[v,k];h=co[v,k];B[v]=h*b0+sqrt(2)*C*s
        after=p+aph[v,k]*(C*(h-1)-b0*s/sqrt(2));e=np.mean(abs(p)**2);ar=np.mean(abs(after)**2)
        iv=max(iv,abs(2*(e-ar)+np.mean(b0*b0)-np.mean(B[v]*B[v]))/(1+2*e+np.mean(b0*b0)))
        if policy!='fresh':
            if hi==len(pool):pool.append((slot,after))
            else:pool[hi]=(slot,after)
        peak=max(peak,2*e/.04);ct+=1;last_slot=slot
    Y=np.fft.fft(B,axis=1)[:,z0['take']]/D*sqrt(G*ETA_B/UB)*corr[:,None];eff=G*corr*corr;ampout=EU*np.sum((1-1/eff)*np.sum(abs(Y)**2,axis=1))/.121
    return Y,dict(weights_startup_pj=starts/cols,weights_topup_pj=top/cols,if_paid_cold_each_visit_pj=total_cold/cols,
       normalized_data_and_all_idler_loop_gain_elec_pj=amp/cols,full_native_output_gain_elec_pj=ampout/cols,
       partial_elec_pj_per_column=((starts+top)/.25+amp+ampout)/cols,max_guide_media_mean_pump_mw=peak,
       peak_weight_hold_ns=holds,max_data_hold_ns=max_data_gap*.04,total_unique_stored_pair_heads=sum(len(p) for p in heads.values()),
       peak_heads_per_mask=max((len(p) for p in heads.values()),default=0),physical_reuse_events=reuses,
       scheduled_guide_visits=ct,timed_slots=last_slot+H,finite_burst_gvectors_per_second=cols/((last_slot+H)*.04),
       scheduled_peak_data_inflight=min(H,cols) if schedule=='groups' else (cols if schedule=='phase' else 1),
       smallest_return_mode_energy_ratio=minimum_mode,max_individual_boost_db=float(10*np.log10(max(eff))),max_conservation_error=iv)


def test(n,K,life,schedule,policy,lossns,aperture,g=.179,G=16.):
    cols=17;w,v,x=target(n,cols,life);y,r=stage(w,x,K,g,G,life,schedule,policy,lossns,aperture);z,s=stage(v,y,K,g,G,life,schedule,policy,lossns,aperture)
    truth=np.array([b@a@i for a,b,i in zip(w,v,x)]);f=1000/(2*n*n)
    return dict(n=n,K=K,life=life,columns=cols,schedule=schedule,policy=policy,linear_return_db_per_ns=lossns,inband_return_filter=aperture,g=g,G=G,
       independent_columns_aggregate=relative(z[:-1],truth[:-1]),bounded_stress=relative(z[-1],truth[-1]),max_per_column=float(max(np.linalg.norm(z-truth,axis=1)/np.linalg.norm(truth,axis=1))),
       partial_fj_mac=(r['partial_elec_pj_per_column']+s['partial_elec_pj_per_column'])*f,first=r,second=s)


def main():
    rows=[]
    for n,K in ((16,2),(32,2),(64,4)):
        for life in (1,17):
            for sch in ('single','groups','phase'):
                for policy,loss,ap in (('fresh',0.,False),('fixed',0.,False),('fixed',0.,True),('oracle',0.,True),('matched',0.,True),
                                       ('fixed',.2,True),('fixed',1.,True)):
                    rows.append(test(n,K,life,sch,policy,loss,ap))
    record(41,parent=[19,38],name='Field-state QND pump recirculation with flight-time constraints for independent fresh-W calls and repeated dense W×X',
      construction='One physical mixed SFG/DFG guide with eight 40ps slots of flight. Event schedule enforces at least eight slots between uses of the same data/accumulator and between returns of the same weight pulse. Compare one vector at a time, groups of eight interleaved vectors, and all 17 columns visiting a mask before advancing it. Each distinct (W,mask) maintains as many independently optical-storage heads as timing requires. A cold head has full raw mirrored programs. On reuse the exact output pump waveform is returned through a tunable coherent coupler; fixed injection repays only modeled linear loss, an oracle repays measured complex mode overlap, or a paid-unknown ideal matched spectral projection additionally removes orthogonal distortions. Optional fixed finite-band pass filter keeps only actual program teeth; it cannot erase in-band distortion. The exact depleted QND rotation and data/accumulator brightness run through both native matrix layers, with no post-last-use refill or assumed perfectly restored pumps.',
      hypothesis='Energy saved by a reused pump depends on which optical field really returns, how long it waits, and on the number of distinct heads physically in flight, even for fresh matrices where each internally repeated Fourier program can be retained. A returning weight can also inherit energy from an already bright common accumulator. A mode-overlap estimate on isolated visits need not predict an autonomous fixed-injection circuit.',
      falsifier='Run 17 independent columns, each with its own W pair or one pair shared for all 17 and an orthogonal constant-preserving final stress, on a single physical nonlinear guide. Record all startup and topup photons for both mirror control bands, actual wait time and per-vector throughput, retained X/all-read-band amplification and finite native output. Vary extra linear delay loss from 0 to 1dB/ns beyond 0.8dB base and guide. The return model pays loss only on a real next use. Oracle control, matched projection and ideal all-frequency preservation are clearly distinguished.',
      constraints='Aperture cleaning along with independent sum/difference physical delay/material loss must preserve the conjugate relationship of both pump waveforms. This favorable matched-return model assumes equal normalized survival for the widely separated control wavelengths. Local unbalanced devices require the four-field solver in 040. Delays may exceed tens of ns and substantial external optical storage; actual loss, thermal stabilization and DC energy are unpriced. The switch/timing circuits, source mirror converter, final native comb translator, scalar optical-intensity gain correction, bright-pump quantum noise and native ASE still need independent support. The displayed per-matrix guide rate is finite-burst; one cannot multiply the active nonlinear MAC/visit by a 25GHz throughput for a single recurrent vector without the in-flight states.',tested=rows)
if __name__=='__main__':main()
