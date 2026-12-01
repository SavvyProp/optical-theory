"""Optimal passive fanout and coherent fanin for fixed block field capacities."""
from math import ceil,pi,sqrt,log2
import numpy as np
from bs_modes import relative,record,BRIGHTNESS
from nyquist import program
from bs_maps import grid
from parametric import pack
from flat_envelope import timefield
from residue_time import data
from temporal_depletion import solve
from distribute import EU,RET,stationary,qp


def routes(U,style):
    g,L=U.shape; tiny=1e-12*max(1.,np.max(U));positive=U+tiny
    if style=='optimal':
        u,s,vh=np.linalg.svd(positive,full_matrices=False);p=abs(u[:,0]);q=abs(vh[0]);sigma=s[0]
        f=positive*p[:,None]/(sigma*q[None,:]);c=positive*q[None,:]/(sigma*p[:,None])
    elif style=='uniform':
        f=np.full_like(U,1/g);c=np.full_like(U,1/L);sigma=float(np.max(U/np.sqrt(f*c)))
    elif style=='global':
        t=np.sum(positive**2,axis=1);rr=np.sum(positive**2,axis=0);t/=sum(t);rr/=sum(rr)
        f=np.broadcast_to(t[:,None],U.shape);c=np.broadcast_to(rr[None,:],U.shape);sigma=float(np.max(U/np.sqrt(f*c)))
    else:raise ValueError(style)
    assert np.allclose(f.sum(axis=0),1) and np.allclose(c.sum(axis=1),1)
    assert np.all(sigma*np.sqrt(f*c)>=U*(1-1.e-9))
    return f,c,sigma


def prep(w,b,L,style,block,k,guard,extra_bit=.4,splitter_loss_bit=0.):
    m,n=w.shape;K=ceil(n/L);wp=np.pad(w,((0,0),(0,K*L-n)));groups=ceil(m/b);cap=b*K+ceil(guard/L)
    U=np.zeros((groups,L));rawgrid=grid(K,b,'coarse_output')
    for j in range(groups):
        for i in range(L):
            aa=wp[j*b:(j+1)*b,i::L];arr=np.zeros((b,K),complex);arr[:len(aa)]=aa
            if block=='rms':U[j,i]=k*np.linalg.norm(aa)
            else:U[j,i]=k*np.max(abs(timefield(pack(arr,rawgrid),512)))
    f,c,sigma=routes(U,style);extra=extra_bit*log2(L)+splitter_loss_bit*(ceil(log2(groups))+log2(L))
    eta=10**(-(1.3+extra)/10); intrans=10**(-(.5+extra/2)/10);G=sigma**2/eta
    H=np.zeros_like(wp,dtype=complex);parts=[];meta=[]
    for i in range(L):
        for j in range(groups):
            arr=wp[j*b:(j+1)*b,i::L];lambda_=sigma*sqrt(f[j,i]*c[j,i]);
            z,(nr,norm,pn,ht),_=program(arr,np.eye(K),b,cap,lambda_,False)
            H[j*b:(j+1)*b,i::L]=z;parts.append((f[j,i],norm,pn,ht));meta.append((j,i,nr))
    return dict(b=b,L=L,K=K,n=n,m=m,groups=groups,H=H[:,:n],greq=G,sigma=sigma,sigma_uniform=float(np.max(U)*sqrt(groups*L)),
                f=f,c=c,extra=extra,intrans=intrans,eta=eta,parts=parts,meta=meta,cap=cap,lambda_rms=float(np.linalg.norm(U)),
                max_optimality_residual=float(np.max(abs(sigma*np.sqrt(f*c)-U))) if style=='optimal' else None)


def stage(z,x,pre,epi,life):
    L=z['L'];K=z['K'];m=z['m'];n=z['n'];b=z['b'];eps=epi/L
    ws,ref=stationary(z['parts'],eps,life);xp=np.pad(x,((0,0),(0,L*K-n)));out=np.zeros((len(x),m),complex);lin=out.copy();wm=rm=0.;invmax=0.;gain=z['greq']/pre;heads=ceil(285.7/(40/L));counts=len(ws)
    for a,((f,norm,pn,h),(j,i,nr)) in enumerate(zip(z['parts'],z['meta'])):
        if norm<1.e-15:continue
        D=len(pn);xf=np.fft.ifft(xp[:,i::L],n=D,axis=1)*D;d=sqrt(EU*z['intrans']*f*pre)*xf;wp=sqrt(ws[a])*abs(pn)/norm
        idler,p,q,inv,_=solve(abs(d),wp,np.full(D,sqrt(ref)),pi/eps);invmax=max(invmax,inv)
        field=idler*np.exp(1j*np.angle(d)+1j*np.angle(pn));take=K-1+np.arange(nr)*K
        read=sqrt(gain*z['eta']/z['intrans']*z['c'][j,i]/EU)
        out[:,j*b:j*b+nr]+=read*np.fft.fft(field,axis=1)[:,take]/D
        lin[:,j*b:j*b+nr]+=read*np.fft.fft(h*d,axis=1)[:,take]/D
        wmode=min(1.,float(np.mean(np.mean(p*wp,axis=1)**2)/ws[a]**2));rmode=min(1.,float(np.mean(np.mean(q,axis=1)**2)/ref))
        wm+=ws[a]*(1+(life-1)*(1-RET*wmode))/life;rm+=rmode/counts
    assert relative(lin,x@z['H'].T)<2e-5
    h=min(heads,counts*life);refburst=ref*(h+(counts*life-h)*(1-RET*rm))/life
    amp=EU*((pre-1)*np.mean(np.sum(abs(x)**2,axis=1))+(1-1/gain)*np.mean(np.sum(abs(out)**2,axis=1)))/.121
    return out,dict(energy_pj=(wm+refburst)/.25+amp,max_mw=(ref+max(ws))*1000/(40/L),amp_pj=amp,max_invariant=invmax)


def targets(n,m,b,L,case):
    w,v,x=data(n,m,L,'ones' if case=='ones' else 'dense')
    if case=='disjoint':
        for aa in (w,v):
            mm,nn=aa.shape
            for j in range(mm):aa[j,np.arange(nn)%L!=(j//b)%L]*=.02
            aa/=np.linalg.norm(aa,axis=1)[:,None]
        rng=np.random.default_rng(8371);x=rng.normal(size=(6,n))+1j*rng.normal(size=(6,n));x[-1]=1
        x/=np.maximum.reduce([np.ones(len(x)),*(np.max(abs(t),axis=1) for t in (x,x@w.T,x@w.T@v.T))])[:,None]
    return w,v,x


def run(n,m,b,L,case,style,block,k,lossbit,epi=1.):
    w,v,x=targets(n,m,b,L,case);a=prep(w,b,L,style,block,k,16,splitter_loss_bit=lossbit);d=prep(v,b,L,style,block,k,16,splitter_loss_bit=lossbit)
    pre=max(1.,a['greq']/100,d['greq']/100);y,fa=stage(a,x,pre,epi,17);z,fd=stage(d,y,pre,epi,17);truth=x@w.T@v.T
    Q=d['H']@qp(a,pre,1.58)@d['H'].conj().T+qp(d,pre,1.58);f=1000/(2*n*m)
    return dict(n=n,m=m,b=b,L=L,case=case,style=style,block_scale=block,k=k,lossbit=lossbit,epi=epi,weight_life=17,
         first_required_field_factor=a['sigma'],uniform_for_same_target_blocks=a['sigma_uniform'],ratio_to_frobenius=a['sigma']/a['lambda_rms'],
         first_required_total_power_gain_db=float(10*np.log10(a['greq'])),peak_device_gain_db=float(10*np.log10(max(pre,a['greq']/pre,d['greq']/pre))),
         max_first_factor_equation_error=a['max_optimality_residual'],first_data_split_range=[float(np.min(a['f'])),float(np.max(a['f']))],
         first_combiner_range=[float(np.min(a['c'])),float(np.max(a['c']))],
         basis_pair=relative(d['H']@a['H'],v@w),loaded_ordinary=relative(z[:-1],truth[:-1]),loaded_stress=relative(z[-1],truth[-1]),
         max_native_ideal_coordinate=float(max(np.max(abs(t)) for t in (x,x@w.T,truth))),noise_rms=float(np.sqrt(np.trace(Q).real/(n*BRIGHTNESS))),
         paired_burst_partial_fj_mac=(fa['energy_pj']+fd['energy_pj'])*f,mean_slot_max_mw=max(fa['max_mw'],fd['max_mw']),
         programmable_binary_input_splitters=L*(a['groups']-1) if style=='optimal' else a['groups']-1,
         programmable_binary_output_combiners=a['groups']*(L-1) if style=='optimal' else L-1,
         visits=L*a['groups'],guide_uses=n*m/(L*a['groups']),global_source_frequency_union_guard_upper=L*a['cap'],global_source_frequency_union_active=b*a['K']*L,
         first=fa,second=fd)


def main():
    rows=[]
    for n,m,b,L in ((23,31,2,4),(32,32,3,4),(64,64,2,8)):
        for case in (('dense','disjoint','ones') if n==m else ('dense','disjoint')):
            for block,k in (('rms',1.65),('peak',1.05)):
                for style,loss in (('uniform',0.),('global',0.),('optimal',0.),('optimal',.07)):
                    rows.append(run(n,m,b,L,case,style,block,k,loss))
    record(32,parent=30,name='Perron-optimal per-stripe optical fanout and groupwise coherent fanin for nonuniform arbitrary block matrices',
       hypothesis='A single shared fanout for all spectral residues and one common output-sum ratio can overattenuate matrices whose rows emphasize different spectral residues. Given a nonnegative per-block field requirement U[g,l], determine the physically best common gain with freely chosen lossless input and output trees.',
       construction='Let f[g,l] be input power fractions with unit column sums, c[g,l] be the output-combiner power fractions with unit row sums. A common field scale t realizes U when t sqrt(f c) bounds U entrywise. For nonnegative top singular vectors U q=σp and Uᵀp=σq, let f[g,l]=U[g,l]p[g]/(σ q[l]), c[g,l]=U[g,l]q[l]/(σ p[g]). Both sums equal one and their geometric product realizes U exactly at t=σ. Conversely for any nonnegative x,y of unit norm, sum y[g]U[g,l]x[l] ≤t sqrt(sum f[g,l]x[l]² sum c[g,l]y[g]²) ≤t. Thus t_min=σmax(U). For disconnected or zero blocks, use arbitrarily small positive regularization or solve independent components. This result assumes exact per-block capacities. It does not bound a different architecture or derive the physical capacity of a guide.',
       falsifier='Compare optimal routing to uniform and separable global routing at identical block capacity minima, matrix, source, native fields and four-field propagation. U is either κ times block Frobenius or a sampled conservative raw projection peak times margin. The latter is approximate over continuous time and the finite-band strong compiler can introduce residuals. Test independent full dense weights, condition-one all-ones invariance and full-rank dense targets where each row group primarily uses a different stripe. Include 0.07dB per traversed programmable tree level as routing sensitivity.',
       constraints='Same ideal 030 time sorter, 40/L ps gates, emitter and native compactor. P power budgets include short reference startup and 17-column mask reuse; source and phase/coupler writing, feedback, and final converter unpriced. Input/output routing ratios are W-specific and require O(LG) programmable couplers or retiming. Uniform and global configurations still need actual passive distribution and combining, their count is distinct from independently tunable ratios. Global shaped pump frequency union is bounded by L times the per-stripe cap because compensated residue carriers are distinct even when only one stripe is active per slot.',tested=rows)
if __name__=='__main__':main()
