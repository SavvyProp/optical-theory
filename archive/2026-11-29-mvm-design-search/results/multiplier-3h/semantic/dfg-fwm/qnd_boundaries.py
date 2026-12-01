"""Single supplied optical W comb → matched sum/difference programs → native
output after true finite-pump broadband carrier translation and sideband filter.
"""
from math import pi,sqrt
import numpy as np
from qnd_pair import UB,ETA_A,ETA_B,RATIO,EU,RET
from qnd_full import compile,order
from qnd_mismatch import step,shift
from residue_time import data
from bs_modes import relative,record


def integrate(s0,q0,g,kind,steps=20):
    s=abs(s0).copy();y=np.zeros_like(s);q=np.broadcast_to(q0,s.shape).copy()
    count=max(steps,int(np.ceil(5*g*(np.max(s)+np.max(q)))))
    if kind=='copy':
        def rhs(s,y,q):return (g*q*y,g*q*s,-g*s*y)
    else:
        def rhs(s,y,q):return (-g*q*y,g*q*s,g*s*y)
    for i in range(count):
        old=(s,y,q);a=rhs(*old);b=rhs(*(v+h/(2*count) for v,h in zip(old,a)));c=rhs(*(v+h/(2*count) for v,h in zip(old,b)));d=rhs(*(v+h/count for v,h in zip(old,c)))
        s,y,q=(v+(x+2*j+2*k+z)/(6*count) for v,x,j,k,z in zip(old,a,b,c,d))
    phase=np.exp(1j*np.angle(s0));return s*phase,y*(phase.conj() if kind=='copy' else phase),q


def layer(z,xspec,g,G,K,gcopy,gread,r,ext,copy_policy,copier,steps=6):
    n,m,D=z['n'],z['m'],z['D'];F=np.fft.fftfreq(D)*D;B=len(xspec);base=xspec*sqrt(UB*ETA_A);a=np.fft.ifft(base,axis=1)*D;b=np.zeros_like(a);prev=0;etaR=RET;H=8
    count=0;source_seed=source_mono=core_pump=input_amp=state_amp=0.;touched=0;skew=0.;peakcopy=peakdata=outwrong=0.;qpmax=0;mono=[None]*H;R0=r/gcopy;P=z['weights']/(g*sqrt(G*ETA_A*ETA_B*K));gseg=g/sqrt(K)
    for cycle in range(K):
        for k in order(n,'symmetric_dispersed',cycle):
            raw=P[k];s,d=raw.copy(),raw.conj().copy()
            if copier:
                seed=raw/np.sinh(r);head=count%H;old=mono[head];q=np.full(D,R0,complex)
                if old is None or copy_policy=='fresh':source_mono+=2*R0**2
                else:
                    q=etaR*old+(1-etaR)*R0;source_mono+=2*(1-etaR)*R0**2
                so,dd,qo=integrate(seed,abs(q),gcopy,'copy');s=np.tanh(r)*so;d=dd*np.exp(1j*np.angle(q));mono[head]=np.mean(qo)*np.exp(1j*np.angle(np.mean(q)))
                source_seed+=(RATIO-1)/RATIO*np.mean(abs(seed)**2)
                skew=max(skew,float(np.linalg.norm(d-np.conj(s))/max(1e-15,np.linalg.norm(s))))
                peakcopy=max(peakcopy,2*np.mean(abs(q)**2)/.04)
            else:core_pump+=2*np.mean(abs(raw)**2)
            a=shift(a,np.exp(2j*pi*(k-prev)/n*F));prev=k;ss=np.broadcast_to(s,a.shape).copy();dd=np.broadcast_to(d,a.shape).copy();
            peakdata=max(peakdata,((RATIO-1)/RATIO*np.mean(abs(s)**2)+(RATIO+1)/RATIO*np.mean(abs(d)**2))/.04)
            for _ in range(steps):a,b,ss,dd=step(a,b,ss,dd,gseg,gseg,1/steps)
            count+=1
            if count<K*n:
                lost=1-10**(-(.2+.3/sqrt(K))/10);input_amp+=lost*np.mean(abs(a)**2)/RATIO/.121;state_amp+=lost*np.mean(abs(b)**2)/.121
    Bspec=np.fft.fft(b,axis=1)/D;mask=np.isin(F,np.arange(1,m+1));eps=10**(-ext/20);filtered=Bspec*np.where(mask,1.,eps);xf=np.fft.ifft(filtered,axis=1)*D
    read_q=pi/(2*gread);_,yo,qout=integrate(xf,np.full(D,read_q),gread,'read');spec=np.fft.fft(yo,axis=1)/D;spec=np.roll(spec,-1,axis=1)
    # Terminal native selector is a second finite rejection filter; propagate
    # its entire output spectrum, not just the intended positive-frequency bins.
    spec*=np.where(np.isin(F,np.arange(m)),1.,eps);dose=g*g*n*np.sum(abs(base)**2,axis=1);corr=dose/(-np.expm1(-dose))
    allout=spec*sqrt(G*ETA_B/UB)*corr[:,None];output_amp=EU*np.mean((1-1/(G*corr*corr))*np.sum(abs(allout)**2,axis=1))/.121
    mp=np.mean(qout,axis=1)/read_q;read_phys=(RATIO-1)/RATIO*read_q**2;rw=read_phys*(1-etaR*min(1.,float(np.mean(abs(mp)**2))))
    ideal=np.roll(filtered,-1,axis=1)*np.where(np.isin(F,np.arange(m)),1.,eps)*sqrt(G*ETA_B/UB)*corr[:,None]
    return allout,dict(cold_input_weight_elec_pj=source_seed/.25,mirror_mono_elec_pj=source_mono/.25,if_independently_supplied_dual_pumps_elec_pj=core_pump/.25,
        native_converter_cold_elec_pj=read_phys/.25,native_converter_warm_elec_pj=rw/.25,native_converter_mean_mw=read_phys/.04,
        native_converter_loaded_versus_same_filtered_ideal_field=relative(allout,ideal),native_mode_leak_power_fraction=float(np.sum(abs(allout[:,m:])**2)/np.sum(abs(allout)**2)),
        peak_generated_pair_derelative=skew,copy_reference_mean_peak_mw=peakcopy,max_core_input_mean_mw=peakdata,
        max_terminal_db=float(10*np.log10(G*max(corr)**2)),data_loop_and_aux_elec_pj=input_amp+state_amp,native_final_amp_elec_pj=output_amp,
        partial_with_warm_translator_elec_pj=(source_seed+source_mono+core_pump+rw)/.25+input_amp+state_amp+output_amp,
        partial_with_cold_translator_elec_pj=(source_seed+source_mono+core_pump+read_phys)/.25+input_amp+state_amp+output_amp)


def test(n,K,kind,gc,gr,r,ext,pol,copier):
    w,v,x=data(n,n,1,kind);x=x[[0,1,5]];a=compile(w);d=compile(v);xi=np.pad(x,((0,0),(0,a['D']-n)));par=(.179,16.,K,gc,gr,r,ext,pol,copier)
    y,s=layer(a,xi,*par);z,q=layer(d,y,*par);truth=x@w.T@v.T;out=z[:,:n];f=1000/(2*n*n)
    return dict(n=n,K=K,case=kind,gcopy=gc,gread=gr,copy_r=r,rejection_db=ext,pump_policy=pol,single_incoming_weight_comb_drives_both_physical_bands=copier,
         ordinary=relative(out[:-1],truth[:-1]),stress=relative(out[-1],truth[-1]),max_field_error_outside_native=float(np.max(abs(z[:,n:]))),
         partial_elec_fj_mac_with_warm_read=(s['partial_with_warm_translator_elec_pj']+q['partial_with_warm_translator_elec_pj'])*f,
         partial_elec_fj_mac_with_cold_read=(s['partial_with_cold_translator_elec_pj']+q['partial_with_cold_translator_elec_pj'])*f,
         first=s,second=q)


def main():
    rows=[]
    for n,K in ((16,2),(32,2),(64,4)):
        for kind in ('dense','ones'):
            for gc,gr,r,ext,pol,copier in ((.179,.179,.881,30,'fixed',False),(.5,.5,.881,30,'fixed',False),
              (.179,.179,.881,30,'fixed',True),(.5,.5,.881,30,'fixed',True),(1.,1.,.5,30,'fixed',True),
              (1.,1.,.881,30,'fixed',True),(1.,1.,1.4,30,'fixed',True),(2.,1.,.881,30,'fixed',True),
              (1.,1.,.881,20,'fixed',True),(1.,1.,.881,40,'fixed',True),(1.,1.,.881,30,'fresh',True)):
                rows.append(test(n,K,kind,gc,gr,r,ext,pol,copier))
    record(42,parent=[38,40,41],name='One incoming optical weight spectrum, depleted conjugating copier and loaded native frequency translator for the full QND stage',
       construction='Physically obtain both QND writer beams from one optically supplied Fourier-mask spectrum: seed the difference-frequency optical signal of a monochromatic-pumped nondegenerate OPA, with the sum-frequency idler empty. Apply tanh(r) attenuation on the amplified original. In undepleted mode the two issued fields are equal conjugate spectra for any optical input. The copying pump sits at twice the read-band carrier; model a finite traveling-wave OPA at every retarded time, eight in-flight reference heads, coherent fixed reinjection and single-frequency return filtering. Propagate both actual issued controls in the full four-field matrix core even when imperfectly matched. Filter positive result teeth and downconvert them from b to the native a carrier with a real, finite, stimulated CW reference at b−a+one pitch. Include a second finite native cleanup mask and propagate its entire emitted complex spectrum into the next independent matrix. No spectrally resolved signed receivers or electronic vector rewrite.',
       hypothesis='A nominally inexpensive full-Hankel optical core may become dominated by making its two required conjugate weights and translating the output with one finite pump each. A physical OPA with empty idler gives a cosh/sinh amplitude mismatch; fixed attenuation equalizes mean fields in the weak-seed limit only. Strong optical programs can distort both spectra differently. The final translator is intentionally before the high-gain terminal booster to limit its load.',
       falsifier='Solve loaded three-wave copying and native translation, and separately compare perfectly independently supplied twin coherent programs as a control. Sweep copier/read coupling from .179 to 2 per sqrt(pJ), gain r=.5/.881/1.4, cold/retained CW copying pump and 20–40dB sideband rejection. Deliver all surviving out-of-native frequencies to W2 and measure native and leaked outputs. Replace the previous assumed two shaped-pump source charge with actual raw seed plus the mono copy pump, and charge read reference, data/accumulator and terminal physical added gain. Fresh programs are prepared on every mask visit here; genuine closed kept-mask scheduling is a separate condition and may require the copier on each small topup.',
       constraints='A distinct nondegenerate broadband OPA, flat matched main SFG/DFG guide, passive filtering, frequency conversion to native mode and real optical boosts are included at sensitivity slopes, each with actual pulse route and no DC prices. A fixed .8dB plus physical guide return and 99% mode retention apply to mono control, room for support electronics remains outside. Incoming weight already uses the Fourier mask encoding for W. Compiling unknown raw W, pump/clock/writer DC, bright quantum covariance, unequal/wavelength-dependent material phase mismatch, and spatial-mode polarization losses remain unpriced. Single-mode copying is necessarily noisy for arbitrary coherent inputs; this record treats its classical field and per-event photon draw only. The main core still uses the favorable .179/sqrt(pJ) matched slope and finite phase schedule from 038.',tested=rows)
if __name__=='__main__':main()
