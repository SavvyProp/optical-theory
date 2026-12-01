"""Fully complex SFG+DFG solver with independent couplings and walk-offs."""
from math import pi,sqrt
import numpy as np
from qnd_full import compile,order
from qnd_pair import UB,ETA_A,ETA_B,RATIO
from residue_time import data
from bs_modes import record,relative


def step(a,b,s,d,cs,cd,h):
    def rhs(a,b,s,d):return (-np.conj(cs)*np.conj(s)*b+cd*d*np.conj(b),cs*s*a+cd*d*np.conj(a),-np.conj(cs)*np.conj(a)*b,-np.conj(cd)*a*b)
    q=rhs(a,b,s,d);r=rhs(*(y+.5*h*v for y,v in zip((a,b,s,d),q)));t=rhs(*(y+.5*h*v for y,v in zip((a,b,s,d),r)));u=rhs(*(y+h*v for y,v in zip((a,b,s,d),t)))
    return tuple(y+h/6*(f+2*g+2*z+k) for y,f,g,z,k in zip((a,b,s,d),q,r,t,u))


def shift(x,ph):return np.fft.ifft(np.fft.fft(x,axis=-1)*ph,axis=-1)


def layer(z,x,g,G,K,scenario,steps,policy,comp):
    n,m,D=z['n'],z['m'],z['D'];f=np.fft.fftfreq(D)*D;g0=g*(2/pi if scenario=='binary_poling' else 1.);eta0=g0/sqrt(K)
    rel,phase,delta,dly,mid,segments={'matched':(0.,0.,0.,0.,0.,0),'one_pct':(.01,0.,0.,0.,0.,0),'five_pct':(.05,0.,0.,0.,0.,0),
     'ten_pct':(.10,0.,0.,0.,0.,0),'angle':(0.,.08,0.,0.,0.,0),'qpm':(0.,0.,.6,0.,0.,0),'five_fs':(0.,0.,0.,.005,0.,0),
     'fifty_fs':(0.,0.,0.,.05,0.,0),'two_hundred_fs':(0.,0.,0.,.2,0.,0),'mixed':(.03,.05,.2,.05,.025,0),
     'sequential_1':(0.,0.,0.,0.,0.,1),'sequential_4':(0.,0.,0.,0.,0.,4),'binary_poling':(0.,0.,0.,0.,0.,0)}[scenario]
    Sratio=1+rel/2;Dratio=1-rel/2;cs=Sratio*eta0;dd=Dratio*eta0*np.exp(1j*phase);bal=np.conj(cs)/dd if comp else 1.
    base=x*sqrt(UB*ETA_A);a=np.fft.ifft(base,n=D,axis=1)*D;b=np.zeros_like(a);initial=a.copy();prev=0;inv=0.;power=0.;fresh=0.;sx=0.;modes=[]
    P=z['weights']/(g0*Sratio*sqrt(G*ETA_A*ETA_B*K)) if comp else z['weights']/(g*sqrt(G*ETA_A*ETA_B*K))
    if segments:steps=max(steps,2*segments);steps=int(np.ceil(steps/(2*segments))*2*segments)
    slopes=np.array([0.,mid,dly,-dly]);lp=np.exp(-2j*pi*slopes[:,None]/40*f[None,:]/(2*steps));start=np.exp(2j*pi*slopes[:,None]/40*f[None,:]/2)
    for c in range(K):
        for k in order(n,policy,c):
            a=shift(a,np.exp(2j*pi*(k-prev)/n*f));prev=k
            s=np.broadcast_to(P[k],a.shape).copy();d=np.broadcast_to(np.conj(P[k])*bal,a.shape).copy();setS=s[0].copy();setD=d[0].copy()
            pS=np.mean(abs(s[0])**2);pD=np.mean(abs(d[0])**2);pulse=(RATIO-1)/RATIO*pS+(RATIO+1)/RATIO*pD;fresh+=pulse;power=max(power,pulse/.04)
            if dly:s=shift(s,start[2]);d=shift(d,start[3]);b=shift(b,start[1])
            I1=np.mean(abs(b)**2+abs(s)**2+abs(d)**2,axis=1);I2=np.mean(abs(a)**2-abs(s)**2+abs(d)**2,axis=1)
            for t in range(steps):
                cc=cs;dc=dd*np.exp(1j*delta*((t+.5)/steps-.5))
                if segments:
                    take=((t*2*segments)//steps)%2;cc=2*cc if take==0 else 0.;dc=2*dc if take==1 else 0.
                if dly:b=shift(b,lp[1]);s=shift(s,lp[2]);d=shift(d,lp[3])
                a,b,s,d=step(a,b,s,d,cc,dc,1/steps)
                if dly:b=shift(b,lp[1]);s=shift(s,lp[2]);d=shift(d,lp[3])
            if dly:b=shift(b,start[1]);s=shift(s,start[2]);d=shift(d,start[3])
            er1=np.max(abs(np.mean(abs(b)**2+abs(s)**2+abs(d)**2,axis=1)-I1));er2=np.max(abs(np.mean(abs(a)**2-abs(s)**2+abs(d)**2,axis=1)-I2));inv=max(inv,max(er1,er2)/(1+max(I1)+max(abs(I2))))
            rs=abs(np.mean(s*np.conj(setS),axis=1)/pS)**2;rd=abs(np.mean(d*np.conj(setD),axis=1)/pD)**2;modes.append((np.mean(rs),np.mean(rd)))
    aret=shift(a,np.exp(-2j*pi*prev/n*f));reca=np.fft.fft(aret,axis=1)/D
    dose=g0*g0*n*np.sum(abs(base)**2,axis=1);fac=dose/(-np.expm1(-dose));Y=np.fft.fft(b,axis=1)[:,z['take']]/D*sqrt(G*ETA_B/UB)*fac[:,None]
    return Y,dict(invariant=inv,retained_all_frequencies_error=relative(aret,initial),retained_native_error=relative(reca[:,:n],base),
        retained_out_of_band_fraction=float(np.sum(abs(reca[:,n:])**2)/np.sum(abs(reca)**2)),residual_imaginary_time_accumulator_fraction=float(np.sum(b.imag**2)/np.sum(abs(b)**2)),
        worst_bounded_input_recovery=relative(aret[-1],initial[-1]),fresh_dual_weight_pj=fresh,peak_guide_control_mw=power,
        min_return_program_mode_ratio=float(np.min(modes)),highest_terminal_gain_db=float(10*np.log10(G*max(fac)**2)))


def test(n,K,case,scenario,comp,steps,g=.179):
    w,v,x=data(n,n,1,case);x=x[[0,1,5]];a=compile(w);d=compile(v);G=16.;policy='symmetric_dispersed'
    y,r=layer(a,x,g,G,K,scenario,steps,policy,comp);z,s=layer(d,y,g,G,K,scenario,steps,policy,comp);truth=x@w.T@v.T
    return dict(n=n,K=K,case=case,scenario=scenario,scalar_program_balance_calibration=comp,g_single=g,G=G,steps=steps,
       ordinary=relative(z[:-1],truth[:-1]),bounded_stress=relative(z[-1],truth[-1]),first=r,second=s,
       pair_fresh_drive_only_fj_mac=(r['fresh_dual_weight_pj']+s['fresh_dual_weight_pj'])*1000/(.25*2*n*n))


def main():
    rows=[]
    for n,K in ((8,2),(16,2),(32,2),(64,4)):
        for ca in ('dense','ones'):
            names=['matched','five_pct','angle','fifty_fs','mixed','binary_poling'] if n>=32 else ['matched','one_pct','five_pct','ten_pct','angle','qpm','five_fs','fifty_fs','two_hundred_fs','mixed','sequential_1','sequential_4','binary_poling']
            for s in names:
                for c in ((False,True) if s in ('five_pct','angle','mixed','binary_poling') else (True,)):
                    rows.append(test(n,K,ca,s,c,6 if n>=32 else 12))
    record(40,parent=38,name='Co-propagating full-complex QND Fourier/Hankel accumulation with unequal sum/difference coupling, pump phase and group walkoff',
      construction='Integrate all four complex traveling optical fields across every visit of the 038 matrix program. Independent SFG and DFG coefficients cs,cd satisfy b′=cs S a+cd D a*, a′=−cs* S* b+cd D b*, S′=−cs* a* b, D′=−cd* a b. Propagate true accumulated b and all emitted data Fourier bins through the next phase-coded visit. Compare fixed relative pump phase/amplitude, longitudinal phase mismatch, midpoint-compensated independent group delays, and alternating conversion-only/downconversion-only regions with equal integrated process strength. Optionally correct D(0)/S(0)* by cs*/cd and rescale overall raw optical source. This fixes the small-signal balance, while unequal physical coupling strengths still give unequal pump backaction.',
      hypothesis='The exact retained-input symmetry and finite-cycle state depend on real time-domain b and equal process coefficients. Distinct grating Fourier coefficients, phase and group velocity mismatch can spoil them across hundreds of closely spaced encounters. Simultaneous quasi-phase matching is physically possible for other processes; this specific equal broadband pair remains unmeasured.',
      falsifier='Check both independent photon invariants over all modes and all guide visits with RK4 and symmetric linear dispersion steps. Compare full native output, discarded data-side frequencies, imaginary accumulator fraction, and retained actual data with its original state. A two-period binary poling sign(cos Ksz + cos Kdz) has equal Fourier coefficients 4/π² for independent spatial phases, vs 2/π for a single first-order square grating; using a single-process slope directly overstates amplitude coupling by π/2 in this design and drive-energy efficiency by (π/2)². Under independent positive carriers this sign-of-sum choice maximizes their equal weighted real Fourier sum. The matched physical result can be compared to exact 038 rotations.',
      constraints='Uses complete complex classical envelopes with group delays on a finite FFT grid and independent 40ps controls, 5–200fs differential walkoff, and optional midpoint delay alignment. Output filtering after the native positive idlers, scalar norm correction and per-pass ideal loss restoration remain as 038; reported costs here are fresh drive only, to expose QPM and separate unequal physical pump photon energies. Alternating-region trials grant doubled local couplings at half duty, requiring higher material strength or a longer device. Extrapolated common slope .179/sqrt(pJ) is sensitive to actual frequencies and guide; the real n≈64 implementation still needs simultaneous QPM from ~3.08μm to ~0.616μm under the illustrative 1.5× carrier ratio.',sources=['https://tf.nist.gov/general/pdf/1182.pdf','https://quantum.phys.uni-sofia.bg/saltiel/TalArieSaltielOL07.pdf'],tested=rows)
if __name__=='__main__':main()
