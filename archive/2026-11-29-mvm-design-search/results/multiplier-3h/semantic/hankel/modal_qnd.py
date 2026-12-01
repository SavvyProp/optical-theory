"""Design angular-momentum tags and test every resonant Kerr quartet, including previously vacant transverse modes."""
from collections import defaultdict
from itertools import product,combinations_with_replacement
import json
from datetime import datetime,timezone
import numpy as np
from scipy import fft
from reflectors import OUT,dense,relative
from hankel_qnd import programs
from recompiled_qnd import order
from balanced_bs import coupling
from subvisits import HNU_DATA

def canonical(i,j,k,l):return tuple(sorted((tuple(sorted((i,j))),tuple(sorted((k,l))))))
wanted={canonical(0,3,2,4),canonical(3,5,1,2)}
def physical(tags,include):
    bands=(0,0,0,1,1,-1)
    modes=list(zip(bands,tags))
    if include:
        pool=sorted(set(tags)) if include=='listed' else list(range(min(tags),max(tags)+1))
        modes += [(a,l) for a in (-1,0,1) for l in pool if (a,l) not in modes]
    return modes

def collisions(modes):
    chan=defaultdict(list)
    for i,j in combinations_with_replacement(range(len(modes)),2):
        a,u=modes[i];b,v=modes[j];chan[(a+b,u+v)].append((i,j))
    out=set()
    for ls in chan.values():
        for m,p in enumerate(ls):
            for q in ls[m+1:]:out.add(canonical(*p,*q))
    return out

def pick():
    choices=[]
    for W in (3,4,5,6):
        opts=[]
        for q,v,b,p,r,s in product(range(W),repeat=6):
            if len({q,v,b})<3 or p==r or p+q!=r+b or p+s!=v+b:continue
            if min(q,v,b,p,r,s)!=0 or max(q,v,b,p,r,s)!=W-1:continue
            tags=(q,v,b,p,r,s);base=collisions(physical(tags,False));extra=collisions(physical(tags,True))
            seed=sum(len(set(i+j)&set(range(6)))>=1 and sum(z<6 for z in i+j)>=3 for i,j in extra-wanted)
            opts.append((len(base-wanted),seed,len(extra-wanted),tags))
        if opts:
            a=min(opts)
            choices.append(dict(transverse_mode_count=W,possible_assignments=len(opts),extra_among_six=a[0],directly_driven_unwanted_quartets=a[1],all_extra=a[2],tags=list(a[3])))
    return choices

def wavevectors(modes,cs):
    # Exact desired phase matching imposes two linear constraints. Find the
    # disorder vector with widest remaining mismatch among unwanted quartets.
    R=np.random.default_rng(1125);A=[]
    for (i,j),(k,l) in sorted(cs):
        a=np.zeros(len(modes));a[i]+=1;a[j]+=1;a[k]-=1;a[l]-=1;A.append(a)
    AW=[]
    for (i,j),(k,l) in sorted(wanted):
        a=np.zeros(len(modes));a[i]+=1;a[j]+=1;a[k]-=1;a[l]-=1;AW.append(a)
    AW=np.array(AW);P=np.eye(len(modes))-AW.T@np.linalg.pinv(AW@AW.T)@AW
    if not A:return np.zeros(len(modes)),None
    A=np.array(A);ref=-1;winner=None
    for _ in range(20):
        v=R.normal(size=(150,len(modes)))@P;v/=np.maximum(np.abs(v).max(1)[:,None],1e-12);res=abs(v@A.T).min(1);i=np.argmax(res)
        if res[i]>ref:ref=res[i];winner=v[i]
    return winner,float(ref)

def groups(modes):
    # dE/dz=iγ sum E_i E_j E*_k. Group pairs by their conserved total
    # carrier and orbital angular momentum to include EXACTLY all pathways.
    chans=defaultdict(list)
    for i,j in combinations_with_replacement(range(len(modes)),2):
        a,u=modes[i];b,v=modes[j];chans[a+b,u+v].append((i,j))
    return list(chans.values())

def run(w,X,tags,include,detune,pitch=25.,f=.08,rf=.35,sw=2):
    n=len(w);m=1<<(n-1).bit_length();nfft=1<<(4*n-1).bit_length();ix=(np.arange(n)-n//2)%nfft;ip=(np.arange(2*n-1)-n+1)%nfft
    delta=n-1-2*(n//2);shift=np.exp(2j*np.pi*delta*np.arange(nfft)/nfft);qkeep=np.zeros(nfft,bool);qkeep[(np.arange(-n//8,n+n//8)-n//2)%nfft]=1
    ms=physical(tags,include);cs=collisions(ms);other=cs-wanted;beta,gap=wavevectors(ms,other);beta*=2*np.pi*detune;lo=len(ms);gpaths=groups(ms)
    _,h,D=programs(w,9);K=2*h;seq=order(n,'gray',0);kr,_=coupling(pitch,1.);gamma=kr/2
    rr=.99*10**(-.8/10);tau=10**(-.5/10);E=rf*np.sqrt((np.sum(K*K)/(2*kr**2*.25))/((1+(m-1)*(1-rr))*2/.4));rt=np.sqrt(E)
    bpj=60000*HNU_DATA*1e-3;scale=np.sqrt(bpj*f);fund=np.zeros((3,len(X),nfft),complex);fund[0][:,ix]=X[:,::-1]*scale/np.sqrt(2);fund[1][:,ix]=X*scale/np.sqrt(2)
    R=np.ones(len(X),complex)*rt;S=R.copy();pp=ref=gain=inter=0.;leak=0.;mr=0.;extra_power=0.
    for si,j in enumerate(seq):
        p=K[j]/(np.sqrt(2)*kr*rt);pp+=p@p;spec=np.zeros((lo,len(X),nfft),complex)
        spec[:3]=fund;spec[0][:,ix]*=D[j][::-1];spec[1][:,ix]*=D[j]
        spec[3][:,ip]=-1j*p[None,:]
        if si:ref+=np.mean(np.maximum(E-rr*abs(R)**2,0)+np.maximum(E-rr*abs(S)**2,0))
        else:ref+=2*E
        spec[4,:,0]=rt*np.exp(1j*np.angle(R));spec[5,:,delta%nfft]=rt*np.exp(1j*np.angle(S))
        st=fft.ifft(spec,axis=2)*nfft;fixed=(abs(st)**2);fixed[:3]=0;fixed[6:]=0;pv=fixed.mean(2,keepdims=True);pred=2*pv.sum(0)-pv;power0=(abs(st)**2).sum(0).mean(1)
        sgn=1.;steps=max(8,int(np.ceil(13*gamma*np.max((abs(st)**2).sum(0)))),int(12*detune));steps=int(np.ceil(steps/(2*sw)))*2*sw
        dt=1/steps;phase=np.exp(1j*beta*dt/2)[:,None,None];idx=np.zeros((lo,1,1));idx[3]=1
        def rhs(z):
            out=np.zeros_like(z)
            for entries in gpaths:
                tot=sum((1 if a==b else 2)*z[a]*z[b] for a,b in entries)
                for a,b in entries:
                    out[a]+=tot*z[b].conj()
                    if a!=b:out[b]+=tot*z[a].conj()
            return 1j*sgn*gamma*(out-pred*z)
        for k in range(steps):
            st*=phase;a=rhs(st);b=rhs(st+dt*a/2);c=rhs(st+dt*b/2);d=rhs(st+dt*c);st+=dt*(a+2*b+2*c+d)/6;st*=phase
            if (2*k+2)%(2*steps//sw)==steps//sw:
                st[3]*=-1;sgn*=-1
                en=(abs(st)**2).mean((1,2))
                inter+=(1-10**(-.03/10))*(sum(en[:3])/.121+en[3]/.25+sum(en[4:6])/.4)*1000/n**2
        if sgn<0:st[3]*=-1
        # Static per-mode linear phase is calibrated away at the stage boundary.
        st*=np.exp(-1j*beta)[:,None,None]
        final=(abs(st)**2).sum(0).mean(1);mr=max(mr,float(np.max(abs(final-power0)/power0)))
        sf=fft.fft(st,axis=2)/nfft;R=sf[4,:,0];S=sf[5,:,delta%nfft];fund=sf[:3];fund[0][:,ix]*=D[j][::-1];fund[1][:,ix]*=D[j]
        gain+=np.mean(np.sum(abs(fund)**2,axis=(0,2)))*(1-tau)/.121*1000/n**2
        e=np.sum(abs(sf[6:])**2,axis=(0,2));leak=max(leak,float(np.max(e/final)));extra_power+=np.mean(e);fund[:,:,~qkeep]=0
    y=fund[2][:,ix]/scale;term=np.mean(np.sum(abs(y)**2,axis=1))*60000*HNU_DATA*(1-f)/(.121*n*n)
    return y,dict(total_modes=lo,extra_pair_collisions=len(other),nondispersive_mode_offsets=beta.tolist(),unwanted_minimum_mismatch_cycles=None if gap is None else gap*detune,
        highest_unwanted_mode_energy_fraction=leak,unwanted_dump_per_slot_pj=extra_power/m,photon_conservation=mr,program_source=pp*1000/(.25*n**2),
        references=ref*1000/(.4*n*n),gain=gain,interfaces=inter,terminal=term,total_fj_mac=(pp/.25+ref/.4)*1000/n**2+gain+inter+term)

def main():
    opts=pick();rows=[]
    for n in (8,16,32):
        ws=dense(n,261126);rg=np.random.default_rng(9915+n);x=rg.uniform(-np.sqrt(3),np.sqrt(3),(3,n));target=x@ws[0].T@ws[1].T
        for choice in opts[:2]:
          for inc,det in [(False,0.),('listed',0.),('listed',1.),('listed',3.)]:
            y,A=run(ws[0],x,choice['tags'],inc,det);z,B=run(ws[1],y,choice['tags'],inc,det)
            rows.append(dict(width=n,chosen_labels=choice,include_unlaunched_transverse_modes=bool(inc),modal_propagation_span_cycles=det,
                 pair_complex_rms=relative(z,target),pair_imag=np.linalg.norm(z.imag)/np.linalg.norm(target),stage_a=A,stage_b=B))
        print(n,flush=True);save(opts,rows,False)
    save(opts,rows,True)
def save(options,rows,done):
    d=dict(sequence=67,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='059/061/064',
       name='Assign orbital angular-momentum labels and propagate every allowed Kerr quartet, including unlaunched transverse modes',
       construction='Label each of the three native rails, upper programmable pump, upper reference and lower reference with an integer angular momentum. Require P+q_B=R+b and P+S=q_S+b in both center-carrier class and orbital index. Enumerate every assignment on 3–6 consecutive mode labels, rank exact unwanted pair-sum degeneracies, and choose candidate labels before field propagation. Once legitimate labels are specified, include every Kerr term with valid total angular momentum and carrier, rather than retaining only the two desired quartets. Retain all transverse labels used by the source throughout the three center-carrier bands. Optional mode-dependent propagation offsets preserve the two desired equalities while pushing remaining phase-matched quartets away.',
       hypothesis='Folded multiport FWM may be physically isolated using angular-momentum selection, but three different native spatial modes force many neighboring unlaunched guided states. A mathematically valid set of six occupied channels need not remain closed under nonlinear propagation. Suppression by phase mismatch has to be demonstrated jointly, not assumed.',
       falsifier='Exhaustive discrete mode labels, full simultaneous finite field/P/R/S plus all other allowed spatial carriers, broad frequency FFT per mode, all Kerr permutations including non-target activation and initially dark states, positive/negative Kerr sections with selective π flips to P. Compare six-only vs all modes, several phase mismatches, independent dense matrices and every produced native real/imaginary response; report generated dark-mode energy, photon conservation, exact competing quartet count and physical energy.',
       assumptions='Equal nonlinear spatial overlap for all angular-momentum-allowed quartets is a deliberately adverse idealization; actual waveguide mode profiles can suppress some terms. Mode offsets optimized independently at band centers; obtaining them simultaneously in one waveguide over the whole bandwidth and matching group delay is unverified. Raw source may generate additional carriers outside the three band-center families, which are assumed phase-mismatched here. Signed spatial-mode convention uses physical pump phase −π/2; same grid input and output. No learned correction on the newly enlarged mode manifold. Material signs, interface costs and gain remain conditional.',mode_search=options,rows=rows)
    tmp=OUT/'proposal-067.tmp';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'proposal-067.json')
if __name__=='__main__':main()
