"""Test whether the *joint* Bragg pump/reference state survives loaded Kerr phase."""
import json
from datetime import datetime,timezone
import numpy as np
from coherent_bands import OUT,dense,fit,indices,relative
from flat_swap import couple
from balanced_bs import coupling,grid,ledger,RET,EFF_P,EFF_R
from subvisits import HNU_DATA

def register(n,temporal_size):
    m=np.arange(temporal_size); bins=np.arange(n)
    times=2*np.pi*m/temporal_size; taps=np.arange(2*n-1)-(n-1)
    return np.exp(1j*np.outer(bins,times)),np.exp(-1j*np.outer(bins,times)),np.exp(-1j*np.outer(taps,times)),taps

def filter_spectrum(t,limit):
    coeff=np.fft.ifft(t)
    freq=np.fft.fftfreq(len(t))*len(t)
    frac=np.sum(abs(coeff[np.abs(freq)>limit+.01])**2)/np.sum(abs(coeff)**2)
    coeff[np.abs(freq)>limit+.01]=0.
    return np.fft.fft(coeff),float(frac)

def one_stage(h,s,visits,x,*,paired,guard,diff,gamma,f=.5,ghz=25.,oversample=8):
    n=len(x);nt=2**int(np.ceil(np.log2(oversample*n)))
    data_basis,aux_basis,mask_basis,idx=register(n,nt)
    k=np.full(len(h),visits); sched=ledger(h,s,k,f,ghz,1.,'paired_resets' if paired else 'one_reference')
    bs,_=coupling(ghz,1.); geom=grid(n,ghz)
    eR=sched['reference_pulse_pj'];hi=HNU_DATA*geom['idler_center_thz']/geom['native_center_thz']
    q=x.astype(complex)*np.sqrt(f);a=np.zeros_like(q)
    rc=None;Pcharge=Rcharge=0.;r_broad=p_broad=map_err=0.;max_load=0.;filter_fj=0.
    for l,tap in enumerate(h):
        intended=tap/visits
        eP=np.sum(abs(intended)**2)/(bs*bs*eR)
        pc=intended@mask_basis/(bs*np.sqrt(eR))
        Pcharge+=eP
        if l==0 or paired:rc=np.full(nt,np.sqrt(eR),complex);Rcharge+=eR
        for j in range(visits):
            if j>0:
                rem=np.mean(abs(pc)**2);Pcharge+=max(0,eP-RET*rem);pc*=np.sqrt(eP/rem)
            if j>0 or (l>0 and not paired):
                rem=np.mean(abs(rc)**2);Rcharge+=max(0,eR-RET*rem);rc*=np.sqrt(eR/rem)
            # Byte-for-byte experimental separation: phase from DATA only. The
            # proposal cannot be promoted if omitted control and data Kerr fail.
            load=(abs(q@data_basis)**2+abs(a@aux_basis)**2)*60000*(HNU_DATA+hi)*1e-3
            max_load=max(max_load,float(np.max(load)))
            dphi=2*bs*gamma*load
            pc*=np.exp(.5j*dphi);rc*=np.exp(.5j*(1+diff)*dphi)
            actual=bs*np.fft.ifft(pc*rc.conj())[idx%nt]
            map_err=max(map_err,float(np.linalg.norm(actual-intended)/np.linalg.norm(intended)))
            q,a=couple(q[:,None],a[:,None],actual[indices(n)])
            q=q[:,0];a=a[:,0]
            load=(abs(q@data_basis)**2+abs(a@aux_basis)**2)*60000*(HNU_DATA+hi)*1e-3
            dphi=2*bs*gamma*load
            pc*=np.exp(.5j*dphi);rc*=np.exp(.5j*(1+diff)*dphi)
            _,pf=filter_spectrum(pc,n-1);_,rf=filter_spectrum(rc,0)
            p_broad=max(p_broad,pf);r_broad=max(r_broad,rf)
            if guard is not None:
                pc,fp=filter_spectrum(pc,n-1+guard);rc,fr=filter_spectrum(rc,guard)
                filter_fj+=1000*(fp*eP/EFF_P+fr*eR/EFF_R)/n**2
    return q*s/np.sqrt(f),dict(worst_effective_kernel_change=map_err,max_program_power_outside_original=p_broad,
                    max_reference_power_outside_original=r_broad,maximum_instantaneous_data_equivalent_pj=max_load,
                    pump_fj_mac=1000*(Pcharge/EFF_P+Rcharge/EFF_R)/n**2,filter_lost_energy_wall_equiv_fj_mac=filter_fj,
                    other_energy=sched['inline_fj_mac']+sched['terminal_fj_mac']+sched['prep_cold_fj_mac'])

def main():
    rows=[]
    for n in (8,16,24):
        rng=np.random.default_rng(5541+n);x=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n))*np.exp(1j*rng.uniform(-np.pi,np.pi,(4,n)))
        mats=dense(n,261126);pg=[fit(w,n,19017+n*97+j,training='unitary',maxiter=450)[:2] for j,w in enumerate(mats)]
        tar=x@mats[0].T@mats[1].T
        for visits in (1,4,8):
            for tag,paired,guard,diff,gamma in [('paired_unguarded',True,None,0.,1.),('stale_reference',False,None,0.,1.),
                       ('paired_matched_guard0',True,0,0.,1.),('paired_matched_guard3',True,3,0.,1.),
                       ('paired_matched_guard8',True,8,0.,1.),('paired_difference_2pct',True,None,.02,1.),
                       ('paired_guard3_difference',True,3,.02,1.),('paired_guard3_highgamma',True,3,.02,2.)]:
                y=x.copy();reports=[]
                for h,s in pg:
                    ans=[one_stage(h,s,visits,v,paired=paired,guard=guard,diff=diff,gamma=gamma) for v in y]
                    y=np.stack([v[0] for v in ans]);r=[v[1] for v in ans]
                    reports.append({k:(float(np.mean([z[k] for z in r])) if k in ('pump_fj_mac','other_energy','filter_lost_energy_wall_equiv_fj_mac') else max(z[k] for z in r)) for k in r[0]})
                rows.append(dict(width=n,base_depth=n,visits_per_mask=visits,scenario=tag,guard_each_side=guard,
                            pair_error=relative(y,tar),conditional_partial_fj_mac=np.mean([v['pump_fj_mac']+v['other_energy'] for v in reports]),
                            stages=reports))
        print(n,flush=True)
    out=dict(sequence=25,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='024',
        name="Correlated reference/program recirculation cancels common loaded Kerr phase in a Bragg Hankel control",
        construction="Local Bragg coupling in time is proportional to P(t)R*(t). If the same data-induced optical phase multiplies both co-propagating pump fields, it cancels exactly even if each pump waveform changes appreciably. Preserve both correlated temporal fields across the identical local mask microvisits; refill both together at each new arbitrary mask, so a freshly injected P is never multiplied by an old data-imprinted reference. Follow the full finite-band coherent field (with conjugate companion) and compare to a reference bank which persists through independently changed P.",
        hypothesis="Scoring each residual pump by overlap with its original waveform can reject a working FWM system. For two-pump Bragg scattering, the mutual coherence kernel is the useful returned resource. Conversely an isolated long-lived reference can corrupt subsequent fresh matrices.",
        falsifier="At each subvisit compute the signal-dependent nonuniform temporal XPM on both pumps from every native and idler mode in both companions, apply both half steps around exact finite-band Bragg coupling, project pumps through finite guards if specified and restore only energy. Test zero/three/eight guard teeth around the original R and P bands, 2% differential response and double Kerr strength, across four complex probes and two separately supplied real W.",
        assumptions="Purposely isolates data-driven XPM acting on the two pumps. Equal cross-Kerr for both is a physical requirement. Pump SPM/XPM from other pumps, nonlinear phase on the data and idler, frequency dependence, finite pulse and additional spurious FWM are excluded pending independent tests. Corrected two-pump h is obtained by Fourier transform of their temporal product. Spectral arithmetic uses 8N-or-more periodic oversampling; unrestricted cases model no filtering over that numerical window. Solver assumes all accepted dual pairs match; 25GHz and reference/weight/preparer scenarios from 024, charged with actual lost pump after filters. Maintains native optical port, additional formal bandwidth for internally generated guard teeth distinguished from 2N source addresses. No extra fixed-matrix intercolumn savings.",rows=rows)
    (OUT/'proposal-025.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
