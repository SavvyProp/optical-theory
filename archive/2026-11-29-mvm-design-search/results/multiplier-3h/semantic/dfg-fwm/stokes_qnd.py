"""Two simultaneous balanced four-wave terms as a product of Stokes operators.
One native-frequency shaped W port, one shared mono reference, one native
spatial read register. Full nonlinear rotation before restoring its optical mode.
"""
from functools import lru_cache
from math import pi,sqrt,ceil
import numpy as np
from scipy.linalg import hadamard
from qnd_pair import ETA_A,ETA_B
from distribute import EU,RET
from bs_modes import record,relative
from residue_time import data


@lru_cache(32)
def geom(n,m,phi):
    C=hadamard(n);Dmax=m+n;D=2**ceil(np.log2(8*(Dmax+n+1)));wt=np.sqrt(np.r_[1.,np.ones(Dmax)*2]);inv=[]
    for j in range(n):
        p=j+1;A=np.zeros((m,Dmax+1));r=np.arange(1,m+1);q=r-p
        A[np.arange(m),abs(q)]+=1. if phi==0 else -np.sign(q);A[np.arange(m),r+p]+=1.
        if phi:A[:,0]=0
        inv.append(np.linalg.pinv(A/wt)/wt[:,None]);assert np.linalg.matrix_rank(A)==m
    return C,Dmax,D,inv


def command(w,phi):
    m,n=w.shape;C,dm,D,iv=geom(n,m,phi);coef=np.vstack([iv[j]@w[:,j] for j in range(n)]);ps=C@coef/n;sp=np.zeros((n,D),complex)
    sp[:,:dm+1]=ps*(1j if phi else 1.);sp[:,-dm:]=np.conj(sp[:,1:dm+1][:,::-1]);return (np.fft.ifft(sp,axis=1)*D).real


def exchange(a,q,b,p,k):
    tx=2*k*np.real(a*np.conj(q));ty=2*k*np.real(b*np.conj(p));cx=np.cos(tx);cy=np.cos(ty);sx=-1j*np.sin(tx);sy=-1j*np.sin(ty)
    return a*cy+q*sy,q*cy+a*sy,b*cx+p*sx,p*cx+b*sx


def diag(fields,phase):
    tot=sum(abs(z)**2 for z in fields)
    return [z*np.exp(1j*phase*(2*tot-abs(z)**2)) for z in fields]


def stage(w,x,K,g,G,epi,life,supp,steps,material,echo=None):
    m,n=w.shape;C,dm,D,_=geom(n,m,0);cc=(command(w,0),command(w,1));kappa=pi/epi;ref=(g/kappa)**2
    # Split physical length instead of pretending K new full-strength passages
    # cost the original propagation loss. Use measured guide loss in material case.
    gseg=kappa/sqrt(K);scale=1/(g*sqrt(G*ETA_A*ETA_B*K));P=[v*scale for v in cc];E=[np.mean(v*v,axis=1) for v in P];base=x*sqrt(EU*ETA_A);B=np.zeros((len(x),D),complex);native=np.zeros_like(B);native[:,1:n+1]=base
    lost=1-10**(-(.2+(.8*2.12 if material else .3)/sqrt(K))/10);ret=.99*10**(-(.8+(.8*2.12 if material else .3)/sqrt(K))/10)
    if echo is not None:
        alt,mismatch,interface=echo
        more=2*alt*interface;lost=1-(1-lost)*10**(-more/10);ret*=10**(-more/10)
    Wmode=np.zeros((2,n));used=np.zeros((2,n));Rmode=0;tc=0;costamp=wc=0.;inv=0.;Qmax=0.;raw=np.zeros_like(B);peak=0.
    for co in range(K):
        ph=co%2;Dphase=1j if ph else 1;seq=np.arange(n) if co%2==0 else np.arange(n)[::-1]
        for j in seq:
            gmask=C[j]*Dphase;inc=native.copy();inc[:,1:n+1]*=gmask;A=np.fft.ifft(inc,axis=1)*D;Q=np.full_like(A,sqrt(ref));pp=P[ph][j];S=np.broadcast_to(pp,A.shape).copy().astype(complex)
            first_a=A.copy();first_b=B.copy();oldab=abs(A)**2+ref;oldbp=abs(B)**2+abs(S)**2
            if echo is not None and supp:
                for h in range(alt):
                    for frac,sgn in ((.25,1.),(.5,-1.-mismatch),(.25,1.)):
                        unit=gseg*frac/(alt*steps)
                        for ss in range(steps):
                            u=diag((A,Q,B,S),sgn*supp*unit/2);u=exchange(*u,unit);A,Q,B,S=diag(u,sgn*supp*unit/2)
            elif supp:
                for _ in range(steps):
                    fields=diag((A,Q,B,S),supp*gseg/(2*steps));A,Q,B,S=exchange(*fields,gseg/steps);A,Q,B,S=diag((A,Q,B,S),supp*gseg/(2*steps))
            else:A,Q,B,S=exchange(A,Q,B,S,gseg)
            inv=max(inv,float(max(np.max(abs(abs(A)**2+abs(Q)**2-oldab)),np.max(abs(abs(B)**2+abs(S)**2-oldbp))))/(1+np.max(oldab)+np.max(oldbp)))
            native=np.fft.fft(A,axis=1)/D;native[:,1:n+1]/=gmask;raw+=2*g/sqrt(K)*np.real(first_a)*pp
            ew=E[ph][j];wd=abs(np.mean(S*np.conj(pp),axis=1))**2/max(ew,1e-20)**2;Wmode[ph,j]+=np.mean(np.minimum(1.,wd));used[ph,j]+=1
            rr=abs(np.mean(Q,axis=1))**2/ref;Rmode+=np.mean(np.minimum(1.,rr));Qmax=max(Qmax,float(np.max(abs(Q/sqrt(ref)-1))));wc+=ew;tc+=1;peak=max(peak,(ref+ew)/.04)
            if tc<n*K:costamp+=lost*(np.mean(abs(A)**2)+np.mean(abs(B)**2))/.121
    # Both increments are fully determined even under static phase-intensity
    # perturbation. Every emitted quadrature, including the unintended one,
    # feeds the next stage after one fixed read-port +π/2 rotation.
    dose=g*g*n*np.sum(abs(base)**2,axis=1);corr=dose/(-np.expm1(-dose));y=1j*np.fft.fft(B,axis=1)[:,1:m+1]/D*sqrt(G*ETA_B/EU)*corr[:,None]
    weak=np.fft.fft(raw,axis=1)[:,1:m+1]/D*sqrt(G*ETA_B/EU);charge=0.
    for p in range(2):
        uv=used[p]>0;charge+=np.sum(E[p][uv]*(1+(used[p,uv]*life-1)*(1-ret*Wmode[p,uv]/used[p,uv])))/life
    h=min(8,tc*life);warm=ref*(h+(tc*life-h)*(1-ret*Rmode/tc))/life;out=EU*np.mean((1-1/(G*corr*corr))*np.sum(abs(y)**2,axis=1))/.121
    return y,dict(weak_first_error=relative(weak,x@w.T),retained_native_error=relative(native[:,1:n+1],base),peak_mono_field_change_relative=Qmax,
        max_optical_pair_photon_conservation_residual=inv,core_visits=tc,mask_reference_source_teeth=2*dm+1,
        whole_raw_first_order_span_thz=2*(dm+n)*.025,program_cold_pj=wc,program_matched_return_pj=charge,warm_mono_pj=warm,
        gain_wall_pj=costamp+out,held_sum_elec_pj=(charge+warm)/.25+costamp+out,fresh_each_visit_elec_pj=(wc+warm)/.25+costamp+out,
        mono_energy_pj=ref,mono_coherent_photons=ref/(EU/60000),single_pass_loss_db=-10*np.log10(1-lost),main_max_mean_mw=peak,maximum_gain_db=float(10*np.log10(G*max(corr)**2)))


def test(n,m,K,g,G,epi,life,supp,steps,case,material=False):
    w,v,x=data(n,m,1,case);x=x.real[[0,1,5]];y,a=stage(w,x,K,g,G,epi,life,supp,steps,material);z,d=stage(v,y,K,g,G,epi,life,supp,steps,material);truth=x@w.T@v.T;f=1000/(2*n*m)
    return dict(n=n,m=m,K=K,g=g,G=G,epi=epi,life=life,relative_diagonal_Kerr=supp,steps=steps,case=case,material_loss=material,ordinary=relative(z[:-1],truth[:-1]),
        bounded=relative(z[-1],truth[-1]),new_W_each_visit_partial_fj_mac=(a['fresh_each_visit_elec_pj']+d['fresh_each_visit_elec_pj'])*f,
        scheduled_partial_fj_mac=(a['held_sum_elec_pj']+d['held_sum_elec_pj'])*f,first=a,second=d)


def main():
    rows=[]
    for n,m,K in ((8,8,2),(16,32,2),(32,32,2),(64,64,4)):
        for ca in (('dense','ones') if n==m else ('dense',)):
            for ep,life,su,steps,mat in ((1.,1,0.,1,False),(1.,17,0.,1,False),(3.,17,0.,1,False),(8.1923,17,0.,1,True),
                (1.,17,.01,6,False),(1.,17,.1,8,False),(1.,17,1.,12,False)):
                rows.append(test(n,m,K,.179,16.,ep,life,su,steps,ca,mat))
    record(49,parent=[20,38,44],name='Native-frequency Bragg plus parametric four-wave mixing as a product of two Stokes operators with a single optical weight comb',
      construction='Four independently accessible spatial/polarization modes A,Q,B,P. Equal phase-matched Bragg and parametric exchange channels can give H=κ(B†P+P†B)(A†Q+Q†A). Both pair coherences and both pair photon totals are conserved. The exact classical flow rotates B,P by 2κ Re(AQ*) and A,Q by 2κ Re(BP*). Launch Q as a monochromatic reference, P as one real-time signed weight comb and B purely imaginary. Then A,Q are undisturbed under arbitrarily strong P depletion. For B=−ib the new b=b_old cos u+P sin u with u=2κ Re(AQ*). Choose data and read frequency carriers equal but distinct spatial modes, and true native positive teeth j+1, i+1. Output requires a passive spatial selection, positive-sideband filter and fixed +π/2 phase, with no nonlinear frequency translation, other pump band or phase-conjugate weight copier. Directly coded real optical weights undergo all nonlinear multiplication in the proposed four-wave guide.',
      hypothesis='Alternate two real-temporal weight representations. With real internal native phase, each column obeys W_ij=c_|r−p|+c_(r+p) using cosine pump weights. With i applied to all input slots, a sine-shaped real-time pump realizes W_ij=−sign(r−p)d_|r−p|+d_(r+p). The endpoint r+p increases strictly and uniquely for each row, so each single-column system spans arbitrary real values. One real Walsh code per column isolates them. Equal numbers of these quadrature cycles make Σ Re(A_k)^2 independent of time for every x and re-enable the scalar finite-load correction. Zero Kerr contamination was tested separately from added ordinary co-polarized phase terms.',
      falsifier='Run the exact local four-field product-of-Stokes flow and two-step native cascades with independently defined square and rectangular matrices. Check both pair photon invariants, mono invariance, actual returned X and all emitted complex read errors. Perturb with diagonal SPM/XPM using symmetric split-step evolution and compare .01/.1/1 times exchange coefficient. Price one shaped control spectrum, finite-flight mono warm return, gain to restore brightness and actual stored-mode survival. Whole first-order spectral width includes raw satellites outside the selected output.',
      constraints='This particular quartic Hamiltonian is a theoretical mode-selection requirement. Equal carrier frequencies do not ensure selectively equal Bragg and two-mode-squeezing coefficients. Both process matching conditions imply degenerate propagation constants inside each modal pair; other quartic terms and spatial mode/polarization crosstalk may also then be resonant. An ordinary co-polarized Kerr guide has diagonal nonlinear phase and additional FWM pathways; the perturbation is a sensitivity, not validation of a device. Commercially available weight encoders and measured QPM/spectral mode isolation are still required. A passband and mode switch remain physical optical parts. A 40ps 8.1923pJ BS-FWM unit-rotation extrapolation from the archive is shown with its longer guide loss; neither that measurement nor the earlier three-way frequency converter demonstrated the proposed Stokes-product MVM.',sources=['https://doi.org/10.1021/acsphotonics.4c02447','https://doi.org/10.1103/PhysRevResearch.7.023108'],tested=rows)
if __name__=='__main__':main()
