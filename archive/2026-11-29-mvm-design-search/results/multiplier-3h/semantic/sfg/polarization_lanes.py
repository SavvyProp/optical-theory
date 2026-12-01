"""Two simultaneous polarization-resolved SFG products per pump frequency."""
import argparse,json
from math import pi,sqrt
import numpy as np
from packed_lanes import tap_guard
from serial_terminal import design
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,COUPLING,sampled_noise
from grouped_circular_stress import to_time
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def layout(w,k,g,slope,gamma,bands=1,weak_share=.5,weak_collect=.5):
    n=len(w);ix=np.arange(n);ds=w[(ix[:,None]+ix)%n,ix]
    ws=np.fft.ifft(ds,axis=1).T*np.exp(2j*pi*np.outer(ix,ix)/n)
    if weak_share==.5:
        groups=np.array_split(ix,2*k*bands)
    else:
        weak=round(n*weak_share);count=k*bands
        nr=[len(v) for v in np.array_split(np.arange(n-weak),count)]
        nv=[len(v) for v in np.array_split(np.arange(weak),count)]
        lengths=[v for q in zip(nr,nv) for v in q];groups=[];start=0
        for v in lengths:groups.append(ix[start:start+v]);start+=v
    weights=np.sqrt([1.-weak_collect,weak_collect]);bank=[]
    for j in range(k):
        seg=groups[2*bands*j:2*bands*(j+1)];lg=max(map(len,seg))
        q=np.zeros((lg,2,(2*bands-1)*n),complex)
        for lane,sl in enumerate(seg):
            if not len(sl):continue
            pol=lane%2;offset=(lane//2)*2*n;slots=np.arange(lg-len(sl),lg)
            q[slots,pol,offset:offset+n]=ws[sl]*10**((.4*slots+.5*(lg-1-slots))/20)[:,None]*(sqrt(2*bands)*k/(weights[pol]*sqrt(g*slope)*COUPLING*(gamma if pol else 1)))
        bank.append((q,[h[-1] if len(h) else -1 for h in seg]))
    return bank

def svrotate(d,p,c,k,gam,eps):
    # Idler rows and data columns; the second data polarization models leakage.
    b=np.empty((p.shape[0],2,2),complex);b[:,0,0]=p[:,0];b[:,0,1]=eps*p[:,1]
    b[:,1,0]=gam*p[:,1];b[:,1,1]=eps*p[:,0]
    u,s,vh=np.linalg.svd(k*b);v=vh.conj().swapaxes(-1,-2);uh=u.conj().swapaxes(-1,-2)
    apply=lambda a,x:np.einsum('sij,bsj->bsi',a,x,optimize=True)
    da=apply(vh,d);ia=apply(uh,c);co=np.cos(s);si=np.sin(s)
    return apply(v,da*co-ia*si),apply(u,da*si+ia*co)
def full(d,p,c,k,gam,eps,steps=14,emit_pump=False):
    a,b=d[...,0],d[...,1];u,v=np.broadcast_to(p,d.shape).transpose(2,0,1);j,l=c[...,0],c[...,1]
    h=k/steps
    def deriv(a,b,u,v,j,l):
        return (-u.conj()*j-gam*v.conj()*l,-eps*(v.conj()*j+u.conj()*l),
                -a.conj()*j-eps*b.conj()*l,-gam*a.conj()*l-eps*b.conj()*j,
                a*u+eps*b*v,gam*a*v+eps*b*u)
    st=[a,b,u,v,j,l];total0=np.sum(abs(d)**2+abs(c)**2,axis=(1,2))
    for _ in range(steps):
        t1=deriv(*st);t2=deriv(*(z+h*x/2 for z,x in zip(st,t1)))
        t3=deriv(*(z+h*x/2 for z,x in zip(st,t2)));t4=deriv(*(z+h*x for z,x in zip(st,t3)))
        st=[z+h/6*(x+2*y+2*w+m) for z,x,y,w,m in zip(st,t1,t2,t3,t4)]
    d=np.stack(st[:2],axis=2);c=np.stack(st[4:],axis=2)
    if np.max(abs(np.sum(abs(d)**2+abs(c)**2,axis=(1,2))/np.maximum(total0,1e-30)-1))>1e-6:
        if steps>=224:raise RuntimeError('Particle-balance failure')
        # originals are in first arguments only; caller retries checked panel.
        raise FloatingPointError('Need more trilinear steps')
    if emit_pump:return d,c,np.stack(st[2:4],axis=2)
    return d,c
def pass_full(d,p,c,k,gam,eps,emit_pump=False):
    for j in [14,28,56,112,224]:
        try:return full(d,p,c,k,gam,eps,j,emit_pump)
        except FloatingPointError:continue
    raise FloatingPointError('Polarization integration did not converge')
def optics(z,ops,period_samples,center_ghz):
    theta,delay,extra=ops
    if theta:
        a,b=z[...,0],z[...,1]
        z=np.stack((np.cos(theta)*a+np.sin(theta)*b,-np.sin(theta)*a+np.cos(theta)*b),axis=-1)
    if delay:
        before=z[...,1];length=before.shape[1];pad=max(4,round(period_samples*.1))
        wide=np.pad(before,((0,0),(pad,pad)))
        f=np.fft.fftfreq(wide.shape[1],d=40/period_samples)-center_ghz/1000.
        z[...,1]=np.fft.ifft(np.fft.fft(wide,axis=1)*np.exp(-2j*pi*f*delay),axis=1)[:,pad:pad+length]
    z[...,1]*=10**(-extra/20)
    return z

def run(q,x,g,slope,gam,eps,rw,bright,mode,up=12,guard=True,pol_ops=None,weak_collect=.5):
    n=x.shape[1];k=len(q);bands=len(q[0][1])//2;up=max(up,8*bands);ns=n*up;h=max(len(seq) for seq,_ in q)-1;irr=np.arange(2*n-1)
    base=to_time(x,ns)*sqrt(bright/k)
    if guard:base=tap_guard(base,h,up,1.5,0.,.3)
    out=np.zeros((len(x),n),complex);opt=0.;leak=[]
    for seq,ends in q:
        d=np.stack((base,np.zeros_like(base)),axis=-1);c=np.zeros_like(d)
        for j,tones in enumerate(seq):
            pumps=to_time(tones,ns).T
            if guard:pumps=np.concatenate((pumps,pumps[:h*up]),axis=0)
            opt+=np.sum(abs(pumps)**2)/ns*PUMP_PHOTON_FJ/1000
            if mode=='depleted':d,c=pass_full(d,pumps,c,COUPLING*sqrt(slope),gam,eps)
            elif mode=='rotation':d,c=svrotate(d,pumps,c,COUPLING*sqrt(slope),gam,eps)
            else:
                c[...,0]+=COUPLING*sqrt(slope)*d[...,0]*pumps[:,0]
                c[...,1]+=COUPLING*sqrt(slope)*gam*d[...,0]*pumps[:,1]
            if j+1<len(seq):
                d*=10**(-.4/20);c=(np.pad(c[:,up:],((0,0),(0,up),(0,0))) if guard else np.roll(c,-up,axis=1))*10**(-.5/20)
                if pol_ops is not None:
                    d=optics(d,pol_ops,ns,25*(n-1)/2)
                    c=optics(c,pol_ops,ns,25*(2*bands*n-2)/2)
        raw=np.fft.fft(c[:,:ns],axis=1)/ns
        for lane,end in enumerate(ends):
            pol=lane%2;band=lane//2;off=2*n*band
            z=raw[:,off:off+2*n-1,pol]*np.exp(-2j*pi*irr*end/n)*sqrt((weak_collect if pol else 1-weak_collect)/(k*bands))
            out+=z[:,:n]*rw[2*band]
            out[:,:-1]+=z[:,n:]*rw[2*band+1]
        leak.append(np.sum(abs(d[...,1])**2)/np.sum(abs(d)**2))
    return out*sqrt(g/(2*bright)),opt,leak

def test(n,k,db,bright,seed,gam,eps,slope,term_target=.65,term_visits=3,cols=16,bands=1,pol_ops=None,calibrated=False,route_loss_db=0.,weak_share=.5,weak_collect=.5):
    gain=10**(db/10);u,c=design(bands,term_target,term_visits,.25,.08,.25,.3);a=c.sum()/sqrt(2*bands);g=gain*a*a*10**(-route_loss_db/10);rw=c*sqrt(2*bands)/a
    tcost=sum(u*u)/.032;rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@ws[0].T;v=t@ws[1].T
    def fit(w):
        ideal=run(layout(w,k,g,slope,gam,bands,weak_share,weak_collect),np.eye(n),g,slope,gam,eps,np.ones(2*bands),bright,'weak',guard=False,weak_collect=weak_collect)[0]
        np.testing.assert_allclose(ideal,w.T,atol=3e-11,rtol=3e-11)
        b=w.astype(complex).copy();best=np.inf
        for i in range(13):
            q=layout(b,k,g,slope,gam,bands,weak_share,weak_collect);z=run(q,np.eye(n),g,slope,gam,eps,rw,bright,'rotation',pol_ops=pol_ops if calibrated else None,weak_collect=weak_collect)[0].T;err=relative(z,w)
            if err<best:best=err;win=q
            if err>best*2 or err<1e-6:break
            b=b+.85*(w-z)
        return win,best
    p,e=fit(ws[0]);q,e2=fit(ws[1]);y,pow0,leak=run(p,x,g,slope,gam,eps,rw,bright,'depleted',pol_ops=pol_ops,weak_collect=weak_collect)
    z=run(q,y,g,slope,gam,eps,rw,bright,'depleted',pol_ops=pol_ops,weak_collect=weak_collect)[0];nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));s=sqrt(PORT_PHOTONS/bright)
    zn=run(q,y+sampled_noise(nr,y.shape,gain)*s,g,slope,gam,eps,rw,bright,'depleted',pol_ops=pol_ops,weak_collect=weak_collect)[0]+sampled_noise(nr,y.shape,gain)*s
    amp=n*bright*PHOTON_PJ*(1-1/gain)/SOA
    def quote(changed):
        cs=(MVMCall(i,n*n,amp,(PumpRead('W',i if changed else 0,pow0,.99),PumpRead('end',0,tcost,1.))) for i in range(17))
        return evaluate(cs,{'W':ReturnPath(.8),'end':ReturnPath(.8+(term_visits-1)*.3)})
    fr=quote(1);re=quote(0)
    return dict(width=n,branches=k,db=db,weak_lane_mask_fraction=weak_share,weak_lane_collection_power=weak_collect,polarization_hop_ops=pol_ops,calibrated_polarization_hops=calibrated,terminal_routing_loss_db=route_loss_db,port_photons=bright,seed=seed,relative_amplitude_vertical=gam,
                relative_cross_polarization_leakage=eps,principal_slope=slope,second_slope=slope*gam**2,
                spectral_bands=bands,pump_distinct_optical_frequencies=n*bands,pump_polarization_frequency_pairs=2*n*bands,pump_span_thz=((2*bands-1)*n-1)*.025,
                separate_idler_polarizations=2,raw_idler_frequency_span=(2*bands*n-2)*.025,compute_visits=sum(len(z) for z,_ in p),
                compute_guides=k,serial_terminal_guides=1,terminal_visits=2*bands*term_visits,terminal_teeth_train=2*bands,terminal_target=term_target,
                spurious_data_polarization_fractions=leak,strong_basis_rms=[e,e2],
                expected_single=np.sqrt((np.sum(abs(y-t)**2)+(gain-1)/bright*y.size)/np.sum(abs(t)**2)),
                pair_noisy=relative(zn,v),pair_deterministic=relative(z,v),weight_opt_pj=pow0,terminal_pump_opt_pj=tcost,
                all_cold_fj=fr['fresh_wall_fj_per_mac'],fresh_W_shared_terminal_fj=fr['wall_fj_per_mac'],same17_all_fj=re['wall_fj_per_mac'])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--widths',type=int,nargs='+',default=[24,48,64]);ap.add_argument('--branches',type=int,nargs='+',default=[2,3])
    ap.add_argument('--gains',type=int,nargs='+',default=[24,25]);ap.add_argument('--ratios',type=float,nargs='+',default=[1.,.6,.3])
    ap.add_argument('--eps',type=float,nargs='+',default=[0.,.15]);ap.add_argument('--slope',type=float,default=4.);z=ap.parse_args()
    for n in z.widths:
        for k in z.branches:
            for db in z.gains:
                for rat in z.ratios:
                    for eps in z.eps:
                        print(json.dumps(test(n,k,db,100000,261126,rat,eps,z.slope),allow_nan=False),flush=True)
