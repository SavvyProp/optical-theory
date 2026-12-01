"""Spectrum-to-temporal Nyquist code and free within-band weight representation.
A maps N public spectral coefficients to M physical spectral bins (A†A=I).
The fixed-frequency public output remains W x. All extra visits and encoded
coordinates are excluded from useful MAC counts.
"""
from math import pi,ceil,sqrt
import numpy as np
from bs_maps import grid,nullres
from bs_modes import BRIGHTNESS,relative,record
from parametric import pack,adversaries
from flat_envelope import sine,arcsine,timefield,spectrum
from bounded_stress import map_vectors
from temporal_depletion import one_layer
from distribute import EU,stationary
from bs_blocks import matrices


def isometry(n,m,code):
    if code=='identity':
        assert m==n;return np.eye(n,dtype=complex)
    if not n<=m<=2*n:raise ValueError('Nyquist taper supports N to 2N physical bins.')
    extra=m-n;w=np.ones(m)
    if extra:
        ang=pi*(np.arange(extra)+.5)/(2*extra)
        w[:extra]=np.sin(ang);w[n:]=np.cos(ang)
    A=w[:,None]*np.exp(-2j*pi*np.arange(m)[:,None]*np.arange(n)[None,:]/n)/sqrt(n)
    assert np.linalg.norm(A.conj().T@A-np.eye(n))<1.e-10
    return A


def crest_bound(A,code):
    m,n=A.shape
    if code=='identity':return float(n**2),float(n**2),np.ones(n,complex)
    # Every column is a translated copy of A[:,0]. Dense-grid maximum plus
    # Lipschitz allowance certifies a bound over continuous time, not just at
    # the N favorable zero-ISI sampling instants.
    D=n*1024;phi=timefield(A[:,0],D)
    curve=np.zeros(D)
    for j in range(n):curve+=np.roll(abs(phi),j*(D//n))
    idx=int(np.argmax(curve));coeff=np.exp(2j*pi*np.arange(m)*idx/D)@A
    arg=np.exp(-1j*np.angle(coeff))
    lip=2*pi*sqrt(n*np.sum((np.arange(m)-(m-1)/2)**2))
    return float(curve[idx]**2),float((curve[idx]+lip/(2*D))**2),arg


def program(rows,A,b,cap,lam,free,iters=38):
    nr,n=rows.shape;m=len(A);g=grid(m,b,'coarse_output')
    target=np.zeros((b,n),complex);target[:nr]=rows/lam
    leftinv=np.linalg.pinv(A)
    raw=target@leftinv
    nb=b*m;l=2**int(np.ceil(np.log2(max(128,8*cap))))
    ids=np.arange(-((cap-nb)//2),cap-(cap-nb)//2)%l;take=np.arange(nb)
    spec=np.zeros(l,complex);spec[take]=pack(raw,g)
    for _ in range(32):
        z=timefield(spec,l);z*=np.minimum(1.,1./np.maximum(abs(z),1e-15))
        new=spectrum(z);spec[:]=0.;spec[ids]=new[ids]
        bm=spec[take][g['idx']]
        bm=bm+(target-bm@A)@leftinv if free else raw
        spec[take]=pack(bm,g)
    pp=spectrum(arcsine(timefield(spec,l)));p=np.zeros(l,complex);p[ids]=pp[ids]
    pn=timefield(p,l);H=sine(pn);matrix=spectrum(H)[take][g['idx']]
    err=matrix@A-target;best=np.linalg.norm(err)
    for _ in range(iters):
        e=np.zeros(l,complex)
        e[take]=pack(err@A.conj().T if free else matrix-raw,g)
        v=timefield(e,l);mag=abs(pn);gp=np.full_like(mag,-1/3)
        np.divide(mag*np.cos(mag)-np.sin(mag),mag**3,out=gp,where=mag>1e-6)
        grad=spectrum(np.sinc(mag/pi)*v+gp*pn*np.real(pn.conj()*v))[ids]
        for step in (1.5,.75,.3,.1):
            new=p.copy();new[ids]-=step*grad;z=timefield(new,l);HH=sine(z);mat=spectrum(HH)[take][g['idx']]
            ee=mat@A-target;score=np.linalg.norm(ee)
            if score<best*(1-1e-12):p,pn,H,matrix,err,best=new,z,HH,mat,ee,score;break
        else:break
        if best<1e-7:break
    return matrix[:nr]*lam,(nr,float(np.linalg.norm(p)),pn,H),float(np.linalg.norm(matrix-raw))


def prep(w,A,b,cap,k,free,code_loss):
    m,n=w.shape;mi=A.shape[0];assert cap>=mi*b
    H=[];data=[];changes=[]
    for j in range(0,m,b):
        rows=w[j:j+b];lam=k*sqrt(len(rows))
        z,(nr,norm,pn,f),d=program(rows,A,b,cap,lam,free)
        H.append(z);data.append((nr/m,norm,pn,f));changes.append(d)
    h=np.vstack(H);loss=1.3+code_loss;gain=m*k*k*10**(loss/10)
    return dict(H=h,parts=data,alpha=np.zeros(m),beta=np.zeros(mi),intrans=10**(-(.5+code_loss)/10),greq=gain,
       info=dict(b=b,cap=cap,loss_db=loss),public_H=h@A,arbitrary_extension_change=float(np.linalg.norm(changes)))


def estimate(p,pre,epi,life,r,inp,out):
    ws,ref=stationary(p['parts'],epi,life);g=len(ws);r0=.99*10**(-1.1/10)
    fw=(1+(life-1)*(1-r0*min(1.,r['mean_regular_matched_weight_energy_ratio'])))/life
    fr=(min(8,g*life)+(g*life-min(8,g*life))*(1-r0*min(1.,r['mean_regular_matched_ref_energy_ratio'])))/(g*life)
    post=p['greq']/pre
    amp=EU*((pre-1)*np.mean(np.sum(abs(inp)**2,axis=1))+(1-1/post)*np.mean(np.sum(abs(out)**2,axis=1)))/.121
    return (ws.sum()*fw+g*ref*fr)/.25+amp


def test(n,m,b,cap,k,code,case,free,code_loss=.5,epi=1.,life=17):
    A=isometry(n,m,code);lower,upper,hot=crest_bound(A,code)
    if case=='dense':
        w,v=matrices(n,n,837);peak=np.ones(n)
    else:
        peak=hot if case=='code_worst' else np.ones(n)
        rg=np.random.default_rng(178+n)
        cm=np.max(abs(peak.imag))>1e-8
        w=map_vectors(peak,peak,rg,cm);v=map_vectors(peak,peak,rg,cm)
    rg=np.random.default_rng(197);x=rg.normal(size=(6,n))+1j*rg.normal(size=(6,n))
    x=np.vstack([x,peak]);sc=np.maximum.reduce([np.max(abs(t),axis=1) for t in (x,x@w.T,x@w.T@v.T)])
    x/=np.maximum(1.,sc)[:,None]
    first=prep(w,A,b,cap,k,free,code_loss);second=prep(v,A,b,cap,k,free,code_loss)
    pre=max(1.,first['greq']/100,second['greq']/100)
    y,_,r=one_layer(first,x@A.T,pre,epi,life,'weight');z,_,d=one_layer(second,y@A.T,pre,epi,life,'weight')
    truth=x@w.T@v.T;h=first['public_H'];q=second['public_H']
    eta1=first['greq']/pre;eta2=second['greq']/pre;nsp=1.58
    nu=lambda H,post:nsp*((pre-1)/pre)*(H@H.conj().T)+nsp*(post-1)*np.eye(n)
    noise=q@nu(h,eta1)@q.conj().T+nu(q,eta2)
    elec=estimate(first,pre,epi,life,r,x,y)+estimate(second,pre,epi,life,d,y,z)
    per=np.linalg.norm(z-truth,axis=1)/np.linalg.norm(truth,axis=1)
    return dict(native_width=n,internal_input_bins=m,b=b,cap=cap,kappa=k,code=code,case=case,free_nullspace=free,
       pi2_pj=epi,same_weight_columns=life,coder_loss_db=code_loss,
       continuous_squared_crest_sampled_lower=lower,continuous_squared_crest_certified_upper=upper,raw_uncoded_max=n*n,
       max_abs_public_truth=max(float(np.max(abs(t))) for t in (x,x@w.T,truth)),max_internal_data_coordinate=float(np.max(abs(x@A.T))),
       induced_undepleted_basis=relative(q@h,v@w),loaded_regular=relative(z[:-1],truth[:-1]),loaded_stress=float(per[-1]),
       max_loaded_sample=float(max(per)),noise_native_units=float(np.sqrt(np.trace(noise).real/(n*BRIGHTNESS))),
       pair_partial_fj_mac=elec*1000/(2*n*n),pure_input_source_fj_mac=EU*1000/(.4*n),
       max_physical_amp_db=float(10*np.log10(max(pre,eta1,eta2))),weight_addresses_per_group=b*m,
       physical_pump_span_thz=(cap-1)*.025,raw_mix_span_thz=(cap+m-2)*.025,
       useful_MACs_per_guide_visit=n*n/ceil(n/b),encoded_MACs_are_not_credited=(m-n)*n,
       footprint_native_encoder_active_input_output_modes=[n,m],free_induced_coeff_distance=first['arbitrary_extension_change'],
       first_pump=r,second_pump=d)


def r26():
    data=[]
    for n,b,k in ((16,2,1.65),(32,3,1.65),(64,2,1.65)):
        for ratio,guard,code,free,loss in ((1,16,'identity',False,0.),(1,16,'nyquist',False,.5),
             (1.25,16,'nyquist',False,.5),(1.25,16,'nyquist',True,.5),(1.5,16,'nyquist',True,.5),(2.,0,'nyquist',True,1.)):
            m=int(n*ratio);cap=b*m+guard
            for case in ('dense','constant','code_worst'):
                data.append(test(n,m,b,cap,k,code,case,free,loss))
    record(26,parent=18,name='Fixed native-frequency Fourier/Nyquist input coding with a redundant matrix representation',
      hypothesis='A diagonal phase code leaves the worst complex input crest N². Mix spectral data coordinates into time-localized Nyquist interpolation pulses via an isometry A, and compile W A†. Every x gives the original public Wx while the actual time-domain peak for even adversarial bounded inputs drops. Redundant M>N internal bins permit arbitrary in-band corrections Z(I−AA†) at unchanged public W.',
      construction='A[k,j]=c_k exp(−2πikj/N)/sqrt(N). Over M from N to 2N consecutive frequencies, paired edge-bin weights obey c_r²+c_(r+N)²=1 and taper smoothly to reduce cardinal pulse tails, implying A†A=I. A fixed broadband frequency processor maps public x to the encoded bins. Each B-row shaped pump is prewarped in a flat BS waveguide; optional projection preserves only W on range(A), allowing otherwise constrained spectral coefficients to reduce the crest. Its coarse output bins are optically reindexed to the original comb. A new encoder before every module and independently chosen next W preserve public stage composition. Only N² useful MACs per vector are counted.',
      falsifier='The supremum over all |x_j|≤1 at retarded time t equals (Σ_j |g_j(t)|)², so phase-aligning the public inputs gives the exact adversarial form. Evaluate a 1024N dense time grid with a continuous Lipschitz upper bound, test full-rank dense unitary W1,W2 that preserve the selected peak vector within unit amplitude, and also test unrelated dense matrices and ordinary held-out data through both loaded guides. Extra physical bins affect source teeth/full raw span and can invalidate wide cases.',
      constraints='A true N→M passive frequency-mode processor is required. Ordinary spectral phase-only dispersion cannot implement this unitary. A mode sorter, phase-stable time lens or decomposed frequency-bin interferometer needs measured bandwidth, insertion, drive and timing. A nominal .5 or 1 dB is only a sensitivity, and all other costs are omitted, including native coarse-idler reindexing. The short-loop energy is an optimistic matched-return estimate with actual single-visit mode survival; autonomous recurrent fields and Kerr XPM are isolated in 019 and 023. Native fields are measured over seven orthogonal/range-controlled tests, not claimed universal hardware precision.',tested=data)
if __name__=='__main__':r26()
