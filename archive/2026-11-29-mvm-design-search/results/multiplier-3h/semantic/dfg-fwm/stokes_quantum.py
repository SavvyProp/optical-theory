"""Bright-state quantum backaction in the two-Stokes exchange candidate.
Exact coherent first-visit characteristic function and a linearized Gaussian
trajectory with all four optical input vacua, retained mono heads and gain.
"""
from math import pi,sqrt,ceil,log2
import numpy as np
from scipy.linalg import hadamard
from bs_modes import record,relative,BRIGHTNESS
from qnd_pair import ETA_A,ETA_B,EU
from stokes_qnd import command
from residue_time import data


def vac(rng,shape):return (rng.normal(size=shape)+1j*rng.normal(size=shape))/2


def stage(w,x,din,K,g,G,epi,states,loss,mode,rng):
    m,n=w.shape;D=2**ceil(log2(2*(m+2*n+3)));h=EU/BRIGHTNESS;C=hadamard(n);k=pi/(epi*sqrt(K));ref=g/(pi/epi);q=np.full(D,ref);source=sqrt(D*h);L=len(din)
    P=[u[:,::u.shape[1]//D]/(g*sqrt(G*ETA_A*ETA_B*K)) for u in (command(w,0),command(w,1))];x0=x*sqrt(EU*ETA_A);B=np.zeros(D,complex);A0=np.zeros(D,complex);A0[1:n+1]=x0;dA=vac(rng,(L,D))*sqrt(h)
    # Specify incoming fluctuations in native coordinate units, including the
    # previous physical stage; remaining spectral bins are coherent vacuum.
    dA[:,1:n+1]=sqrt(EU*ETA_A)*din+sqrt((1-ETA_A)*h)*vac(rng,(L,n));dB=source*vac(rng,(L,D));R=.99*10**(-1.1/10);heads=[None]*8;sid=0;maxdrop=0.;maxspin=0.;gain=10**(loss/10);nsp=1.58
    for cl in range(K):
        ph=cl%2;seq=np.arange(n) if cl%2==0 else np.arange(n)[::-1]
        for j in seq:
            code=C[j]*(1j if ph else 1.);aa=A0.copy();aa[1:n+1]*=code;a=np.fft.ifft(aa)*D;df=dA.copy();df[:,1:n+1]*=code;da=np.fft.ifft(df,axis=1)*D;p=P[ph][j];u=2*k*np.real(a*ref);cu=np.cos(u);su=-1j*np.sin(u)
            dp=source*vac(rng,(L,D));idx=sid%8;dq=source*vac(rng,(L,D))
            if heads[idx] is not None and states=='retained_mono':
                # Only the CW mode survives. Its independent loss reservoir is
                # normalized to preserve the commutator of a coherent input.
                avg=np.mean(dq,axis=1);dq=dq-avg[:,None]+(R*heads[idx]+sqrt(1-R*R)*avg)[:,None]
            if mode=='pumps_classical':dq[:]=0;dp[:]=0
            dv=2*k*np.real(dB*np.conj(p)+B*np.conj(dp));du=2*k*np.real(da*ref+a*np.conj(dq))
            nextda=da-1j*ref*dv;nextdq=dq-1j*a*dv;nextdb=dB*cu+dp*su+(-B*np.sin(u)-1j*p*cu)*du
            B=B*cu+p*su;dB=nextdb;heads[idx]=np.mean(nextdq,axis=1)
            dA=np.fft.fft(nextda,axis=1)/D;dA[:,1:n+1]/=code
            # Formula valid exactly on independent coherent incident modes;
            # encountered coherent amplitudes after visit one are diagnostics.
            if sid==0:
                tau=k*D*h;N=(abs(p)**2)/(D*h);single=np.exp(-N*(1-np.cos(tau)));maxdrop=max(maxdrop,1-min(single))
                maxspin=max(maxspin,np.max(k*np.sqrt(D*h*(abs(a)**2+ref**2))))
            sid+=1
            if sid<K*n and loss:
                dA+=sqrt(h*(gain-1)*2*nsp)*vac(rng,dA.shape);dB+=source*sqrt((gain-1)*2*nsp)*vac(rng,dB.shape)
    dose=g*g*n*np.sum(abs(x0)**2);corr=dose/(-np.expm1(-dose));GG=G*corr*corr;y=1j*np.fft.fft(B)[1:m+1]/D*sqrt(GG*ETA_B/EU)
    dy=1j*np.fft.fft(dB,axis=1)[:,1:m+1]/D*sqrt(GG*ETA_B/EU)
    dy+=sqrt(GG*(1-ETA_B)/BRIGHTNESS)*vac(rng,dy.shape)+sqrt((GG-1)*(2*nsp-1)/BRIGHTNESS)*vac(rng,dy.shape)
    return y,dy,dict(first_exact_coherent_mean_A_fractional_attenuation_max=float(maxdrop),first_stokes_angle_standard_deviation_max=float(maxspin),
          actual_resident_input_noise_native=float(np.sqrt(np.mean(abs(dA[:,1:n+1])**2)/EU)),terminal_power_gain_db=float(10*np.log10(GG)),physical_vacuum_temporal_cells=D)


def test(n,K,case,probe,ep,mode,states,loss,g=.179):
    w,v,x=data(n,n,1,case);x=x.real[probe];rng=np.random.default_rng(83745);L=96;din=vac(rng,(L,n))/sqrt(BRIGHTNESS)
    y,dy,r=stage(w,x,din,K,g,16.,ep,states,loss,mode,rng);z,dz,s=stage(v,y,dy,K,g,16.,ep,states,loss,mode,rng);truth=v@w@x
    resid=z-truth;var=np.mean(np.sum(abs(dz)**2,axis=1));sig=np.sum(abs(truth)**2)
    return dict(n=n,K=K,case=case,input=probe,epi=ep,mode=mode,reference_states=states,loop_loss_db=loss,trajectories=L,
       deterministic=float(np.linalg.norm(resid)/np.linalg.norm(truth)),complex_noise_relative=float(np.sqrt(var/sig)),
       real_signed_noise_at_fullscale=float(np.sqrt(np.mean(dz.real**2))),combined_complex_relative=float(np.sqrt((var+np.sum(abs(resid)**2))/sig)),first=r,second=s)


def main():
    rows=[]
    for n,K in ((8,2),(16,4),(32,4)):
        for probe in (0,5):
            for ep,md,states,loss in ((1.,'quantum','fresh',0.),(1.,'quantum','retained_mono',0.),(1.,'pumps_classical','fresh',.35),
                    (1.,'quantum','retained_mono',.35),(3.,'quantum','retained_mono',.35)):
                rows.append(test(n,K,'ones',probe,ep,md,states,loss))
    record(51,parent=49,name='Stokes-QND bright-reference and shaped-program quantum fluctuations through actual native matrix cascades',
      construction='The conserved operator X=a†q+q†a is the photon number difference after a 50:50 beamsplitter. For two independent coherent modes A,Q it has a Skellam distribution with exact characteristic function exp[(|A|²+|Q|²)(cos t−1)+i 2 Re(A*Q) sin t]. The corresponding expression on the B,P pair proves that a classically unchanged stored A has a small nonzero coherent mean attenuation when the input B is vacuum and P is bright. Separately linearize the exact classical all-four-field rotation around the actual bright fields, retaining derivatives of both rotation angles, independent quadrature vacua of the new W comb, incoming data, mono reference and read register. Return the mono through a CW filter and eight physical heads, with shot-normalized loss injection. Restore optical loss at every visit at 5 dB NF; the complete complex fluctuations are the second matrix input.',
      hypothesis='Zero mean Stokes exchange on the input/reference pair does not imply absence of optical quantum backaction. The reference and shaped beams control operators rather than fixed phases. Coherent-shot fluctuations around bright inputs can limit repeated signed native MVM even when deterministic finite-pump propagation passes.',
      falsifier='Follow 96 independent Gaussian fluctuation trajectories under two independently programmed dense bounded real matrices. Compare quantum pumps vs hypothetical noiseless pumps, fresh vs circulating mono and 0 vs .35dB per traversal loss restored. Normalize FFT temporal cells to the actual shot energy per mode. Report exact first-visit characteristic diagnostics separately from the approximate bright multivisit Gaussian propagation; output numbers use the RMS of the complex error relative to the given public signal.',
      constraints='Computational bandwidth is finite and includes both signs of the first raw idler family. The model linearizes in the quantum fluctuations around the classically balanced mean, excludes higher non-Gaussian state evolution and treats zero extra diagonal Kerr. Terminal norm-correcting gain has no adaptive measurement uncertainty here and fixed coding errors are excluded. Fresh prepared control fields are coherent; a real reciprocal generation scheme can correlate their noises but the one-control Stokes circuit here does not require a conjugating OPA.',tested=rows)
if __name__=='__main__':main()
