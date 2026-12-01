"""Train a fresh arbitrary matrix's physical pump program against loaded unit-scale orthogonal probe ensembles."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy import fft
from scipy.linalg import hadamard
from reflectors import OUT,dense,relative
from folded_qnd import covariance,grid
from hankel_qnd import programs
from recompiled_qnd import order
from balanced_bs import coupling
from subvisits import HNU_DATA

def loaded(w,X,model,*,order2=False):
    n=len(w);pitch,rf,f,stiff,ret=model;raw=n//8;M=n+2*raw;ng=2*n-1;size=fft.next_fast_len(max(2*M-1,ng+M-1))
    _,hs,D=programs(w,9);op=2*hs;seq=order(n,'gray',0);k,ks=coupling(pitch,1/stiff);Bpj=60000*HNU_DATA*1e-3
    RR=.99*10**(-ret/10);Tloss=10**(-.5/10);den=np.sum(op*op)/(2*k*k*.25);rcharge=(1+(len(seq)-1)*(1-RR))*(1+(k/ks)**2)/.4
    ER=rf*np.sqrt(den/rcharge);R0=np.sqrt(ER);S0=R0*k/ks;scale=np.sqrt(f*Bpj);q=np.pad(X,((0,0),(raw,raw)))*scale/np.sqrt(2);v=q.copy();b=np.zeros_like(q)
    R=np.full(len(X),R0);S=np.full(len(X),S0);pr=sr=amp=0.;sk=ks*1.003;dt=.5 if order2 else .25
    for m,j in enumerate(seq):
        if m:sr+=np.mean(np.maximum(ER-RR*R*R,0)+np.maximum(S0*S0-RR*S*S,0))
        else:sr+=ER+S0*S0
        R=R0*np.sign(R);S=S0*np.sign(S);nom=op[j]/(np.sqrt(2)*k*R0);pr+=np.sum(nom*nom);p=np.broadcast_to(nom,(len(X),ng)).copy()
        d=np.ones(M);d[raw:raw+n]=D[j];q*=d;v*=d
        def F(x):return fft.rfft(x,n=size,axis=-1)
        def inv(x):return fft.irfft(x,n=size,axis=-1)
        def derivative(st):
            q,v,b,p,R,S=st;pF=F(p);br=F(b[:,::-1]);out=inv(pF*br)[:,n-1:n-1+M]
            B=F(b);qb=inv(B*F(q))[:,2*raw:2*raw+ng];vb=inv(B*F(v))[:,2*raw:2*raw+ng]
            g=k*R[:,None];h=sk*S[:,None];db=inv(pF*F((g*q+h*v)[:,::-1]))[:,n-1:n-1+M]
            return -g*out,h*out,db,-g*qb-h*vb,k*np.sum(p*qb,axis=1),-sk*np.sum(p*vb,axis=1)
        def inc(z,d,h):return tuple(x+h*y for x,y in zip(z,d))
        st=(q,v,b,p,R,S)
        for _ in range(round(1/dt)):
            a=derivative(st);bb=derivative(inc(st,a,dt/2))
            if order2:st=inc(st,bb,dt)
            else:
                c=derivative(inc(st,bb,dt/2));e=derivative(inc(st,c,dt));st=tuple(x+dt*(y+2*z+2*u+i)/6 for x,y,z,u,i in zip(st,a,bb,c,e))
        q,v,b,p,R,S=st;q*=d;v*=d
        amp+=np.mean(np.sum(q*q+v*v+b*b,axis=1))*(1-Tloss)/.121*1000/n**2
    out=b[:,raw:raw+n]/scale;term=np.mean(np.sum(out*out,axis=1))*60000*HNU_DATA*(1-f)/(.121*n*n)
    pg=1000*pr/(.25*n*n);ref=1000*sr/(.4*n*n)
    return out,dict(program=pg,references=ref,all_rails_gain=amp,terminal=term,total=pg+ref+amp+term)

def fit(w,model,iters,seed):
    n=len(w);m=1<<(n-1).bit_length();H=hadamard(m)[:,:n].astype(float);rng=np.random.default_rng(seed);p=w.copy();stats=[]
    for it in range(iters):
        r=H*rng.choice([-1.,1.],n);z,_=loaded(p,r,model,order2=True)
        F=z.T@r/m;baseline=relative(z,r@w.T);stat=dict(projected_operator=relative(F,w),actual_probe=baseline)
        stats.append(stat);p+=.85*(w-F)
    return p,stats

def main():
    rows=[]
    for n,pitch in ((16,25.),(32,25.),(64,25.),(96,16.),(128,12.5)):
        ws=dense(n,261126);rg=np.random.default_rng(98213+n);test=rg.uniform(-np.sqrt(3),np.sqrt(3),(12,n));factors=np.array([.1,.25,.5,.75,1.,1.,1.,1.,1.,1.,1.,1.]);x=test*factors[:,None]
        for bright,rf in ((.08,.35),(.15,.35),(.25,.12),(.4,.12)):
            model=(pitch,rf,bright,1.,.8)
            for iters in (0,2):
                results=[fit(w,model,iters,n+m*1027) for m,w in enumerate(ws)]
                pp=[g[0] for g in results];pg=[g[1] for g in results]
                for normalize in (False,True):
                    def run(w,x):
                        if normalize:
                            power=np.mean(x*x,axis=1);used=np.maximum(np.sqrt(power),.12)
                            # 1% total input tap, scalar field normalization,
                            # then restore the measured norm at output. The
                            # same scalar used twice, so no useful signal is discarded.
                            photons=60000*.01*np.sum(x*x,axis=1);obs=rg.poisson(photons)/(.01*60000*n)
                            used=np.maximum(np.sqrt(obs),.12);xin=x/used[:,None]
                            y,led=loaded(w,xin,model);y*=used[:,None]
                            added=np.mean(np.sum(x*x,axis=1)*60000*HNU_DATA*np.maximum(1/used**2/.99-1,0))/(.121*n*n)
                            added+=np.mean(np.sum(y*y,axis=1)*60000*HNU_DATA*np.maximum(1-1/used**2,0))/(.121*n*n)
                            led['scalar_gain']=added;led['total']+=added
                        else:y,led=loaded(w,x,model)
                        return y,led
                    u,A=run(pp[0],x);y,B=run(pp[1],u);ref=x@ws[0].T@ws[1].T;group=np.linalg.norm(y-ref,axis=1)/np.linalg.norm(ref,axis=1)
                    V=[covariance(p,n//8,bright) for p in pp];a,v1,p1=V[0];b,v2,p2=V[1];c=b@a
                    gauss=np.sqrt(np.trace(c@c.T/(4*60000)+b@v1@b.T+v2+p2)/(n*np.mean(ref[4:]**2)))
                    er=relative(y,ref);unit=relative(y[4:],ref[4:])
                    rows.append(dict(width=n,grid=grid(n,pitch),internal_power=bright,reference_scaling=rf,iterations=iters,scalar_packet_norm=normalize,train=pg,
                     stage1_cost=A,stage2_cost=B,cost_fj_mac=(A['total']+B['total'])/2,two_stage_loaded=er,unit_brightness_heldout=unit,
                     unit_unloaded_noise_proxy=gauss,unit_combined_proxy=np.hypot(unit,gauss),field_error_by_brightness=group.tolist()))
            print(n,bright,flush=True)
        # Persist completed widths while later training runs.
        save(rows,False)
    save(rows,True)

def save(rows,done):
    d=dict(sequence=60,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='056/057/059',
       name='Compile the folded QND weight comb against the observed finite-pump operator and test generalization on previously unused input amplitudes',
       construction='For each newly supplied W generate dense orthogonal signed Hadamard optical design probes, run the actual nonlinear pump/data simulator and project its result onto the best linear operator F. Update W_program←W_program+0.85(W−F) twice using different input probe signs. The fixed programmed masks then serve unseen external vectors. An optional one-percent optical total-power tap sets only a scalar inlet gain and reciprocal outlet gain, keeping internal pulse RMS near one before the fixed dimmer to make depletion correction transferable across input brightness; neither x coordinates nor outputs are electrically reconstructed.',
       hypothesis='Part of the finite-pump error in 056/059 reflects predictable W- and input-norm-dependent gain compression. A compiler fitted to mean field on orthogonal dense probes may correct it without adding signal-guide visits, while one scalar norm tap could support low-amplitude data. Data-dependent residual and field noise still define the real limit.',
       falsifier='Two distinct supplied dense W; train on ±1 orthogonal groups, test independent held-out uniform vectors and low-amplitude cases using a higher-order full-frequency loaded propagator. Report per-vector error, learned mask and basis consistency, fresh wall energy, packet-normalization gain draw and independently propagated undepleted two-stage gain-noise proxy. Fixed reference and return counted explicitly, with no inter-column reuse.',
       assumptions='Same folded, selective near-degenerate physical 059 assumptions. Mixture has four low-amplitude and eight unit-range inputs; scalar normalization feedback cost charges conditional optical gain yet omits measurement driver energy, response latency/peak and its additional ASE, so low-brightness precision is not certified. Learning two operator projections per fresh matrix is paid offline only: compute/control cost is unpriced and can dominate truly time-varying W. Raw FFT solves the same correlated convolution physics. Held-out Gaussian gain covariance neglects quantum noise of finite pumps; physical coupler mismatch 0.3%.',rows=rows)
    tmp=OUT/'proposal-060.tmp';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'proposal-060.json')
if __name__=='__main__':main()
