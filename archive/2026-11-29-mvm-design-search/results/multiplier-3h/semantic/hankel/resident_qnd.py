"""Retain each shaped QND FWM pump over true consecutive W×X columns in factor-major order."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy import fft
from reflectors import OUT,dense,relative
from statistical_qnd import fit
from folded_qnd import covariance,grid
from recompiled_qnd import order
from hankel_qnd import programs
from balanced_bs import coupling
from subvisits import HNU_DATA
from complex_qnd_calibration import train,cov

def stage(w,X,pitch,f,ref_ratio,mode,sw,store_loss,drift,seed,slot,seed_weight=None,seed_ref=None,wigner=False,slot_order=None):
    n=len(w);K=len(X);N=1<<(4*n-1).bit_length();ix=(np.arange(n)-n//2)%N;upper=(np.arange(2*n-1)-(n-1))%N
    _,a,D=programs(w.real,0);_,b,_=programs(w.imag,0);qu=max(abs(a).max(),abs(b).max())/255
    h=2*qu*(np.rint(a/qu)+1j*np.rint(b/qu));m=len(h);seq=order(n,'gray',0) if slot_order is None else slot_order;mask=np.zeros(N,bool);mask[(np.arange(-n//8,n+n//8)-n//2)%N]=1
    ratio=1-.99*10**(-.8/10);RT=1-ratio;Tr=10**(-.5/10);kr,ks=coupling(pitch,1.);Bpj=60000*HNU_DATA*1e-3;scale=np.sqrt(Bpj*f)
    prfactor=K if mode=='fresh' else 1+(K-1)*ratio
    ER=ref_ratio*np.sqrt((np.sum(abs(h)**2)/(2*kr**2*.25)*prfactor)/((1+(m*K-1)*ratio)*(1+(kr/ks)**2)/.4))
    R0=np.sqrt(ER);S0=R0*kr/ks;R=complex(R0);S=complex(S0);q=np.zeros((K,N),complex);v=q.copy();acc=q.copy();q[:,ix]=X[:,::-1]*scale/np.sqrt(2);v[:,ix]=X*scale/np.sqrt(2)
    g=np.exp(2j*np.pi*(n-1-2*(n//2))*np.arange(N)/N);rng=np.random.default_rng(seed);storage=prog=refs=signal=interfaces=0.;im=0.;depl=0.;bad=0.
    db_extra=.03;eta_store=10**(-store_loss/10);epsi=np.random.default_rng(4301).normal(size=(6,6));epsi=(epsi+epsi.T)/2;cross=np.full((6,6),2.)-np.eye(6)
    def vac(shape):return np.sqrt(HNU_DATA*1e-3/4)*(rng.normal(size=shape)+1j*rng.normal(size=shape))
    def balanced_noise(shape,trans):return np.sqrt(1/trans-1)*(vac(shape)+vac(shape).conj())
    if wigner:
        initial=np.sqrt(1-f)*vac((K,n));dark=vac((K,n));q+=vac(q.shape);v+=vac(v.shape);acc+=vac(acc.shape)
        q[:,ix]=(X*scale+initial+dark)[:,::-1]/np.sqrt(2);v[:,ix]=(X*scale+initial-dark)/np.sqrt(2)
    for mi,i in enumerate(seq):
        tgt=h[i]/(np.sqrt(2)*kr*R0);E=np.vdot(tgt,tgt).real;p0=tgt.copy()
        for u in range(K):
            if mode=='fresh' or u==0:
                pp=tgt.copy();prog+=E
                if wigner:pp+=vac(pp.shape)
            elif seed_weight is not None:
                t=np.sqrt(RT) if seed_weight=='matched' else float(seed_weight)
                amp=(1-t*np.sqrt(RT))/np.sqrt(1-t*t)
                prog+=E*amp**2;pp=t*np.sqrt(RT)*p0+(1-t*np.sqrt(RT))*tgt
                if wigner:pp+=t*np.sqrt(1-RT)*vac(pp.shape)+np.sqrt(1-t*t)*vac(pp.shape)
            elif mode=='project':
                overlap=np.vdot(tgt,p0)/max(E,1e-20);usable=abs(overlap)**2*E
                prog+=max(0.,E-RT*usable);pp=tgt.copy()
            else:
                left=np.vdot(p0,p0).real;prog+=max(0.,E-RT*left);pp=p0*np.sqrt(E/max(left,1e-20))
            if seed_ref is not None and (u or mi):
                t=np.sqrt(RT) if seed_ref=='matched' else float(seed_ref)
                amp=(1-t*np.sqrt(RT))/np.sqrt(1-t*t);refs+=amp**2*(R0**2+S0**2)
                R=t*np.sqrt(RT)*R+(1-t*np.sqrt(RT))*R0;S=t*np.sqrt(RT)*S+(1-t*np.sqrt(RT))*S0
                if wigner:
                    R+=t*np.sqrt(1-RT)*vac(())+np.sqrt(1-t*t)*vac(());S+=t*np.sqrt(1-RT)*vac(())+np.sqrt(1-t*t)*vac(())
            else:
                if u or mi:refs+=max(0.,R0**2-RT*abs(R)**2)+max(0.,S0**2-RT*abs(S)**2)
                else:refs+=R0**2+S0**2
                R=R0*np.exp(1j*np.angle(R));S=S0*np.exp(1j*np.angle(S))
                if wigner and not (u or mi):R+=vac(());S+=vac(())
            if mi and K>1:
                fields=[q[u],v[u],acc[u]]
                storage+=sum(np.vdot(x,x).real for x in fields)*(1-eta_store)/.121*1000/(K*n*n)
                if wigner:
                    for field in fields:field+=balanced_noise(field.shape,eta_store)
                if drift:
                    for field in fields:
                        field*=np.exp(1j*rng.normal(0,drift))
            q[u,ix]*=D[i][::-1];v[u,ix]*=D[i];pf=np.zeros(N,complex);pf[upper]=pp
            if wigner:
                pf=vac((N,));pf[upper]=pp;rr_in=vac((N,));ss_in=vac((N,));rr_in[0]=R;ss_in[0]=S
                st=np.stack([fft.ifft(y)*N for y in (q[u],v[u],acc[u],pf,rr_in,ss_in)])
            else:st=np.stack([fft.ifft(y)*N for y in (q[u],v[u],acc[u],pf)]+[R*np.ones(N),S*np.ones(N)])
            power=abs(st)**2;power[:3]=0;pavg=power.mean(1,keepdims=True);pred=2*pavg.sum(0)-pavg;sign=1.
            def rhs(st):
                q,v,b,p,r,s=st;G=kr*p*r.conj();F=ks*1.003*p*s*g;c=q.conj()*b;d=v*b
                out=np.stack((-G.conj()*b,F*b.conj(),G*q+F*v.conj(),-kr*r*c-ks*1.003*s.conj()*d*g.conj(),kr*p*c.conj(),-ks*1.003*p.conj()*d*g.conj()))
                pow=abs(st)**2;Z=2*pow.sum(0)-pow-pred
                if sign<0:Z+=.01*(cross*epsi)@pow
                return out+1j*sign*.5*kr*Z*st
            steps=max(8,int(np.ceil(9*kr*np.max((abs(st)**2).sum(0)))));steps=int(np.ceil(steps/(2*sw)))*(2*sw);dt=1/steps
            for j in range(steps):
                a=rhs(st);b=rhs(st+dt*a/2);c=rhs(st+dt*b/2);d=rhs(st+dt*c);st+=dt*(a+2*b+2*c+d)/6
                if (2*j+2)%(2*steps//sw)==steps//sw:
                    sign*=-1.;I=(abs(st)**2).mean(1)
                    interfaces+=(1-10**(-db_extra/10))*(sum(I[:3])/.121+I[3]/.25+sum(I[4:])/.4)*1000/(n*n*K)
                    if wigner:st+=fft.ifft(balanced_noise(st.shape,10**(-db_extra/10)),axis=1)*N
            q1,v1,b1,p1,r1,s1=fft.fft(st,axis=1)/N;q1[ix]*=D[i][::-1];v1[ix]*=D[i]
            signal+=sum(np.vdot(z,z).real for z in (q1,v1,b1))*(1-Tr)/.121*1000/(K*n*n)
            q1[~mask]=0;v1[~mask]=0;b1[~mask]=0
            if wigner:
                for l in (q1,v1,b1):
                    l[mask]+=balanced_noise(l[mask].shape,Tr);l[~mask]=vac(l[~mask].shape)
            q[u],v[u],acc[u]=q1,v1,b1
            p0=p1[upper];R=r1[0];S=s1[0];im=max(im,float(np.linalg.norm(p0-tgt)/np.sqrt(E)))
            depl=max(depl,float(1-np.vdot(p0,p0).real/E));bad=max(bad,float(np.max(abs(acc[u]))/scale))
    Y=acc[:,ix]/scale
    if wigner:Y+=np.sqrt(1/f-1)*vac(Y.shape).conj()/np.sqrt(Bpj)
    term=np.mean(np.sum(abs(Y)**2,axis=1))*60000*HNU_DATA*(1-f)/(.121*n*n)
    pw=1000*prog/(.25*n*n*K);rw=1000*refs/(.4*n*n*K)
    return Y,dict(program=pw,two_refs=rw,main_gain=signal,store_gain=storage,section_interfaces=interfaces,terminal=term,
        total_fj_mac=pw+rw+signal+storage+interfaces+term,pump_complex_shift=im,maximum_positive_depletion=depl,full_logical_work=n*n*K,
        program_pulse_uses_per_mask=1 if mode=='fresh' else K,native_rails_modes_to_store=3*K*n,visits_per_batch=m*K,inter_mask_store_delay_ns=(K-1)*slot,
        minimum_data_delay_m=(K-1)*slot*.2,unaligned_throughput_Gvec_s=1/(m*slot),guides_at_1Gvec_s=int(np.ceil(m*slot)))

def main():
    rows=[]
    for n,pitch in ((16,25.),(32,25.),(64,25.),(96,16.),(128,12.5)):
        ws=dense(n,261126);rng=np.random.default_rng(80134+n);x=rng.uniform(-np.sqrt(3),np.sqrt(3),(8,n));bright=.08;rf=.35;sw=2
        # Full-field calibration is expensive but done once per fresh W.
        p=[train(w,pitch,bright,rf,sw,.01,.03,6143+n+j)[-1][0] for j,w in enumerate(ws)]
        for K,mode,loss,dr in [(1,'fresh',0.,0.),(4,'fresh',.05,0.),(4,'power',.05,0.),(4,'project',.05,0.),(8,'power',.1,0.),(8,'project',.1,0.),(8,'power',.3,.005)]:
            # Keep the fixed-reference setpoint used in weight compilation as
            # a programmed operating parameter, rather than silently retraining
            # the optics per batch. The actual correction below only adjusts
            # scalar bias to cancel the changed analytic cold/warm optimum.
            m=len(order(n,'gray',0));lossR=1-.99*10**(-.8/10);pweight=K if mode=='fresh' else 1+(K-1)*lossR
            adjusted=rf*np.sqrt((1+(m*K-1)*lossR)/((1+(m-1)*lossR)*pweight))
            yy,A=stage(p[0],x[:K],pitch,bright,adjusted,mode,sw,loss,dr,9096+n,.32);zz,B=stage(p[1],yy,pitch,bright,adjusted,mode,sw,loss,dr,6672+n,.32)
            tar=x[:K]@ws[0].T@ws[1].T;er=relative(zz,tar);aa,v1=cov(p[0],n//8,bright,.5+sw*.03+(loss if K>1 else 0));bb,v2=cov(p[1],n//8,bright,.5+sw*.03+(loss if K>1 else 0));C=bb@aa[:n];V=C@C.T/(4*60000)+bb@v1[:n,:n]@bb.T+v2
            nr=np.sqrt(np.trace(V)/(n*np.mean(tar**2)));rows.append(dict(width=n,columns=K,reuse=mode,whole_queue_store_db=loss,untracked_rail_drift=dr,source=grid(n,pitch),
                fresh_amortized_fj_mac=(A['total_fj_mac']+B['total_fj_mac'])/2,loaded_heldout_error=er,ordinary_gain_noise_proxy=nr,pair_total_proxy=np.hypot(er,nr),
                per_column_complex_error=(np.linalg.norm(zz-tar,axis=1)/np.linalg.norm(tar,axis=1)).tolist(),stages=[A,B]))
        print(n,flush=True);save(rows,False)
    save(rows,True)
def save(rows,done):
    doc=dict(sequence=66,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='036/037/059/064/065',
      name='Keep each actual folded Hankel program pulse over consecutive columns and price the data queue, waveform imprint and native handoff',
      construction='For general W×X, put all three native signal rails of K independent columns in a round-robin storage queue. Apply one fresh complex programmed Hankel mask to the first column, then reuse its actual returned optical field on the remaining columns before advancing to the next mask. K columns contribute exactly KN² real MACs. Source frequency count stays 2N and guide supports all columns sequentially. Compare fresh-per-column, ordinary power-only spectral return and an explicitly conditional coherent projection onto the programmed waveform. Both fixed reference tones are returned as actual central complex fields across all K×M slots. Two distinct supplied W are compiled separately using full finite Kerr calibration; a new W always pays all first fills.',
      hypothesis='Unlike an unpriced reuse multiplier, the physically returned waveform and the data queue can be simulated end-to-end. Savings may survive small K if residual imprint affects weak programmed teeth less than the source/queue overhead; programmable mode projection should be credited only with its full hardware uncertainty.',
      falsifier='Propagate six complex temporal FWM envelopes with generated reference sidebands, nominal Kerr in managed sections, 1% negative-tensor mismatch, 9-bit source and two independent matrices. Test K=1/4/8, several full wait-path losses and independent phase drift, actual pump spectral distortion, every output column error, modeled Gaussian amplified noise, explicit waiting times/fields, 1Gvector/s guide demand and both real-MAC energy ledgers.',
      assumptions='Fresh group start and drain included, no changing-W reuse and no extrapolation to indefinitely reused pulses. Returned program is filtered to its originally supplied 2N−1 frequencies; original field shape remains in ordinary power mode. The phase-locked project mode assumes an unpriced programmable matched optical filter, which can change rankings. Source strength held at the W compiler calibration. Queue loss in dB is the total for one K-column inter-mask wait, .32ns slot is a conservative scheduling scenario. Gain noise is the small-signal covariance and distributed gain efficiency remains conditional; eventual quantum finite-pump/queue noise, actual negative medium, selective phase tracking, switch insertion and DC costs remain unqualified.',rows=rows)
    f=OUT/'proposal-066.tmp';f.write_text(json.dumps(doc,indent=2)+'\n');f.replace(OUT/'proposal-066.json')
if __name__=='__main__':main()
