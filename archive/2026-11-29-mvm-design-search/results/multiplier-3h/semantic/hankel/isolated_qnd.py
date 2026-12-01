"""Physically separate two four-mode processes to remove the phase-mandated reference-only parametric quartet."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy import fft
from scipy.linalg import hadamard
from reflectors import OUT,dense,relative
from hankel_qnd import programs
from recompiled_qnd import order
from statistical_qnd import fit
from complex_qnd_calibration import cov
from balanced_bs import coupling
from subvisits import HNU_DATA
from folded_qnd import grid

def simulate(w,X,pitch,split,manage,extra,f=.08,rf=.35,g=.03):
    n=len(w);N=1<<(4*n-1).bit_length();idx=(np.arange(n)-n//2)%N;up=(np.arange(2*n-1)-n+1)%N
    _,r,D=programs(w.real,0);_,im,_=programs(w.imag,0);qu=max(abs(r).max(),abs(im).max())/255;K=2*qu*(np.rint(r/qu)+1j*np.rint(im/qu));seq=order(n,'gray',0);m=len(K)
    sel=np.zeros(N,bool);sel[(np.arange(-n//8,n+n//8)-n//2)%N]=1
    delta=n-1-2*(n//2);z=np.exp(2j*np.pi*delta*np.arange(N)/N);kr,ks=coupling(pitch,1.);RT=.99*10**(-.8/10);T=10**(-.5/10);E=rf*np.sqrt((np.sum(abs(K)**2)/(2*kr**2*.25))/((1+(m-1)*(1-RT))*(1+(kr/ks)**2)/.4))
    R0=np.sqrt(E);S0=R0*kr/ks;R=np.full(len(X),R0,complex);S=np.full(len(X),S0,complex);scale=np.sqrt(60000*HNU_DATA*.001*f)
    data=np.zeros((3,len(X),N),complex);data[0][:,idx]=X[:,::-1]*scale/np.sqrt(2);data[1][:,idx]=X*scale/np.sqrt(2)
    pp=refs=amp=interface=route=0.;invar=0.;Rbig=0.;Sbig=0.;qdrift=0.
    if split=='single':sections=[('both',1.)]
    elif split=='serial':sections=[('bragg',1.),('pair',1.)]
    else:sections=[('bragg',.5),('pair',1.),('bragg',.5)]
    for ii,j in enumerate(seq):
        nom=K[j]/(np.sqrt(2)*kr*R0);pp+=np.vdot(nom,nom).real
        if ii:refs+=np.mean(np.maximum(E-RT*abs(R)**2,0)+np.maximum(S0*S0-RT*abs(S)**2,0))
        else:refs+=E+S0*S0
        R=R0*np.exp(1j*np.angle(R));S=S0*np.exp(1j*np.angle(S));data[0][:,idx]*=D[j][::-1];data[1][:,idx]*=D[j]
        spec=np.zeros((6,len(X),N),complex);spec[:3]=data;spec[3][:,up]=nom;spec[4,:,0]=R;spec[5,:,0]=S;st=fft.ifft(spec,axis=2)*N
        start=(abs(st)**2).sum(0).mean(1)
        for number,(kind,length) in enumerate(sections):
            mask=np.ones(6)
            if kind=='bragg':mask[[1,5]]=0
            if kind=='pair':mask[[0,4]]=0
            mask=mask[:,None,None];a=int(kind!='pair');b=int(kind!='bragg');sgn=1
            pow=abs(st)**2;pow[:3]=0;avg=(pow*mask).mean(2,keepdims=True);offset=2*avg.sum(0)-avg
            def rhs(v):
                q,vv,y,p,r,s=v;out=np.zeros_like(v);G=kr*p*r.conj();F=ks*1.003*p*s*z;C=q.conj()*y;H=vv*y
                if a:
                    out[0]=-G.conj()*y;out[2]+=G*q;out[3]-=kr*r*C;out[4]=kr*p*C.conj()
                if b:
                    out[1]=F*y.conj();out[2]+=F*vv.conj();out[3]-=ks*1.003*s.conj()*H*z.conj();out[5]=-ks*1.003*p.conj()*H*z.conj()
                if extra and a and b:
                    h=1j*sgn*kr*extra;out[0]+=h*r*s*z*vv.conj();out[1]+=h*r*s*z*q.conj()
                    out[4]+=h*q*vv*s.conj()*z.conj();out[5]+=h*q*vv*r.conj()*z.conj()
                I=abs(v)**2*mask;out+=1j*sgn*.5*kr*(2*I.sum(0)-I-offset)*v*mask
                return out
            steps=max(4,int(np.ceil(12*kr*(abs(st)**2*mask).sum(0).max()*length)));steps=int(np.ceil(steps/4))*4;dt=length/steps
            for k in range(steps):
                h1=rhs(st);h2=rhs(st+dt*h1/2);h3=rhs(st+dt*h2/2);h4=rhs(st+dt*h3);st+=dt*(h1+2*h2+2*h3+h4)/6
                if manage and (k+1 in (steps//4,3*steps//4)):
                    sgn*=-1;zz=(abs(st)**2*mask).mean((1,2));interface+=(1-10**(-g/10))*(sum(zz[:3])/.121+zz[3]/.25+sum(zz[4:])/.4)*1000/n**2
            zz=(abs(st)**2).mean((1,2));amp+=(1-T)*length*np.sum(zz[:3]*mask[:3,0,0])/.121*1000/n**2
            if number<len(sections)-1:route+=(1-10**(-.1/10))*(zz[2]/.121+zz[3]/.25)*1000/n**2
        final=(abs(st)**2).sum(0).mean(1);invar=max(invar,float(np.max(abs(start-final)/start)));sp=fft.fft(st,axis=2)/N
        data=sp[:3];data[0][:,idx]*=D[j][::-1];data[1][:,idx]*=D[j];data[:,:,~sel]=0
        R=sp[4,:,0];S=sp[5,:,0];Rbig=max(Rbig,float(np.max(abs(R/R0-1))));Sbig=max(Sbig,float(np.max(abs(S/S0-1))))
    y=data[2][:,idx]/scale;term=np.mean(np.sum(abs(y)**2,axis=1))*60000*HNU_DATA*(1-f)/(.121*n*n);p=pp*1000/(.25*n*n);r=refs*1000/(.4*n*n)
    return y,dict(total=p+r+amp+term+interface+route,program=p,references=r,all_physical_signal_paths=amp,managed_interfaces=interface,
        between_process_routing=route,terminal=term,peak_reference_complex_change=[Rbig,Sbig],total_photon_invariant=invar,
        independent_nonlinear_guides=1 if split=='single' else 2,guide_contacts_per_mask=len(sections),signed_sections_per_contact=3 if manage else 1)

def main():
    rows=[]
    for n,pitch in ((16,25.),(32,25.),(64,25.),(96,16.),(128,12.5)):
        ws=dense(n,261126);rg=np.random.default_rng(7771+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(5,n));target=X@ws[0].T@ws[1].T;f=.08;rf=.35
        pp=[fit(w,(pitch,rf,f,1.,.8),2,1793+n+j)[0] for j,w in enumerate(ws)]
        for split,manage,extra,training in [('single',False,1.,0),('single',True,0.,0),('single',True,1.,0),('serial',True,0.,0),('strang',True,0.,0)]+([('strang',True,0.,1)] if n<=64 else []):
            pg=[x.copy() for x in pp]
            if training:
                h=hadamard(1<<(n-1).bit_length())[:,:n].astype(float)
                for k in (0,1):
                    x=h*np.random.default_rng(79+n+k).choice([-1.,1.],n);out=[]
                    for j in range(0,len(h),8):out.append(simulate(pg[k],x[j:j+8],pitch,split,manage,extra)[0])
                    pg[k]=pg[k]+.75*(ws[k]-np.concatenate(out).T@x/len(h))
            Y,A=simulate(pg[0],X,pitch,split,manage,extra);Z,B=simulate(pg[1],Y,pitch,split,manage,extra)
            loss=.5*(1 if split=='single' else 2)+(2*.03 if manage else 0)*len(range(A['guide_contacts_per_mask']))+.1*(A['guide_contacts_per_mask']-1)
            na,v1=cov(pg[0],n//8,f,loss);nb,v2=cov(pg[1],n//8,f,loss);T=nb@na[:n];V=T@T.T/(4*60000)+nb@v1[:n,:n]@nb.T+v2
            noise=np.sqrt(np.trace(V)/(n*np.mean(target**2)));er=relative(Z,target)
            rows.append(dict(width=n,source=grid(n,pitch),layout=split,opposite_sign_sections=manage,mandatory_quartet_relative=extra,compiler_updates=training,
                pair_complex_native_rms=er,conservative_unloaded_gain_noise=noise,combined=np.hypot(er,noise),mean_cost=(A['total']+B['total'])/2,stages=[A,B]))
        print(n,flush=True);save(rows,False)
    save(rows,True)
def save(rows,done):
    d=dict(sequence=69,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='059/064/065/067',
       name='Physically isolate the Bragg and pair-creation guides to remove their mathematically compulsory bright reference-only FWM quartet',
       construction='The desired phase-match relations p+q_B=R+b and p+S=q_S+b imply R+S=q_B+q_S in frequencies, propagation constants and any additive orbital label. The third parametric quartet is forced if all six fields overlap with nonzero tensor coefficient. Instead route q_B,b,P,R through a purely four-field Bragg section and q_S,b,P,S through a separate four-field pair-creation section. They share only b and the same actually loaded P, with no location where R,S,q_B,q_S overlap. Sequence BS then PA or a half-BS/full-PA/half-BS symmetric composition, preserving the original full matched Hankel QND in the small-slot limit. Count both physical guides, all three physical contacts for symmetric scheduling and active interface loss.',
       hypothesis='Adding one nonlinear guide can be preferable to assuming perfect phase-mismatch isolation that conservation laws prohibit. The main penalty is more optical travel and gain; splitting two noncommuting generators introduces a real finite control error that must be compared against the unwanted reference-driven process.',
       falsifier='Compare one single guide retaining or explicitly enabling the mandatory quartic Hamiltonian at full nominal strength, then true separate guides where the overlapping fields physically never meet. All six complex frequency spectra and finite pumps/references propagate, including loaded Kerr, positive/negative sections, all switch loss, output Q and two separate dense W. Optional physical one-step compiler correction on fresh W. Report exact guides/contacts, native accuracy, full source and amplifier paths.',
       assumptions='Separate devices prevent the named reference-only quartet by absence, not by assumed phase mismatch. Other unseeded spatial modes and newly generated optical carrier bands may still mix within each four-field section; 067’s complete angular-mode propagation independently tests why they cannot all be presumed absent. Modal QPM, nonlinear sign reversal, delay/phase networks, finite loaded quantum noise and measured source efficiency remain unqualified. 0.1dB inter-section route, .03dB sign interface and .5dB per normalized physical nonlinear length; conservative whole-stage noise charges the brightest path after all contacts.',rows=rows)
    f=OUT/'proposal-069.tmp';f.write_text(json.dumps(d,indent=2)+'\n');f.replace(OUT/'proposal-069.json')
if __name__=='__main__':main()
