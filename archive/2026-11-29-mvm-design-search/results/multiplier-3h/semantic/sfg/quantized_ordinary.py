"""Finite pump IQ settings, including an ordinary-diagonal nullspace quantizer."""
import json
from math import pi, sqrt
import numpy as np
from ordinary_diagonals import layout,flow
from nonlinear_compiler import iterate
from serial_terminal import design
from inverse_program import PORT_PHOTONS,PHOTON_PJ,COUPLING,SOA,relative,sampled_noise
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def grid(program,n,k,l,g,slope,bits,method,range_kind='global',sweeps=5):
    raw=np.empty((n,2*n-1),complex)
    group=np.array_split(np.arange(n),k*l)
    coeff=np.empty(n)
    for bank,(p,_) in enumerate(program):
        for i,ss in enumerate(group[bank*l:(bank+1)*l]):
            slots=np.arange(len(p)-len(ss),len(p))
            raw[ss]=p[slots,3*n*i:3*n*i+2*n-1]
            coeff[ss]=10**((.4*slots+.5*(len(p)-1-slots))/20)*sqrt(l)*k/(sqrt(g*slope)*COUPLING)
    clip=np.maximum(abs(raw.real).max(axis=1),abs(raw.imag).max(axis=1))
    if range_kind=='global':clip[:]=max(clip)
    levels=2**(bits-1)-1
    step=clip/levels
    qi=np.rint(raw.real/step[:,None]).astype(int)
    qq=np.rint(raw.imag/step[:,None]).astype(int)
    def values():return (qi+1j*qq)*step[:,None]
    first=values()
    ix=np.arange(n)
    angles=np.exp(-2j*pi*np.outer(ix,ix)/n)
    stats=[0.,0.,0.]
    order=np.random.default_rng(889)
    for j in range(2*n-1):
        ids=ix[(ix+j-(n-1)>=0)&(ix+j-(n-1)<n)]
        a=angles[ids]*np.exp(-2j*pi*ix*j/n)[None,:]/coeff[None,:]
        datum=a@raw[:,j]
        resid=a@first[:,j]-datum
        stats[0]+=np.vdot(resid,resid).real
        stats[2]+=np.vdot(datum,datum).real
        if method=='projected':
            basis=a*step[None,:]
            norm=np.sum(abs(basis)**2,axis=0)
            for _ in range(sweeps):
                peak=0
                for m in order.permutation(n):
                    opt=-np.vdot(basis[:,m],resid)/norm[m]
                    di=int(np.clip(round(opt.real),-levels-qi[m,j],levels-qi[m,j]))
                    dq=int(np.clip(round(opt.imag),-levels-qq[m,j],levels-qq[m,j]))
                    if di or dq:
                        qi[m,j]+=di;qq[m,j]+=dq
                        resid+=(di+1j*dq)*basis[:,m];peak+=1
                if not peak:break
        stats[1]+=np.vdot(resid,resid).real
    y=values();result=[]
    for bank,(p,ends) in enumerate(program):
        out=p.copy()
        for i,ss in enumerate(group[bank*l:(bank+1)*l]):
            slots=np.arange(len(p)-len(ss),len(p))
            out[slots,3*n*i:3*n*i+2*n-1]=y[ss]
        result.append((out,ends))
    return result,np.sqrt(np.array(stats[:2])/stats[2]).tolist()

def panel(n,k,l,seed,slope,bits=(3,4,5,6,8),db=25,brightness=100000):
    ga=10**(db/10);u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);alpha=c.sum()/sqrt(l);rw=c*sqrt(l)/alpha;g=ga*alpha**2
    fixed=sum(u*u)/(.008*slope)
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    inp=rng.uniform(-sqrt(3),sqrt(3),(20,n));target=inp@ws[0].T@ws[1].T
    def prog(w):
        mk=lambda a:layout(a,k,l,g,slope)
        out,h,_=iterate(w.astype(complex),w,lambda a:flow(mk(a),np.eye(n),g,slope,rw,brightness,'rotation')[0].T,15,4)
        return mk(out)
    fitted=list(map(prog,ws));nr=np.random.default_rng(seed+1173);s=sqrt(PORT_PHOTONS/brightness)
    noise=[sampled_noise(nr,inp.shape,ga)*s for _ in range(2)]
    sig=n*brightness*PHOTON_PJ*(1-1/ga)/SOA
    for b,mode,rg in [(0,'ideal','global')]+[(b,md,rg) for b in bits for rg in ('global','per-mask') for md in ('nearest','projected')]:
        ps=[];res=[]
        for f in fitted:
            if b:q,e=grid(f,n,k,l,g,slope,b,mode,rg)
            else:q,e=f,[0.,0.]
            ps.append(q);res.append(e)
        y,wp,kept=flow(ps[0],inp,g,slope,rw,brightness,'depleted')
        z=flow(ps[1],y+noise[0],g,slope,rw,brightness,'depleted')[0]+noise[1]
        def cost(ch):
            return evaluate((MVMCall(i,n*n,sig,(PumpRead('W',i if ch else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17)),{'W':ReturnPath(.8),'end':ReturnPath(1.4)})['wall_fj_per_mac']
        yield dict(n=n,k=k,l=l,db=db,brightness=brightness,seed=seed,slope=slope,iq_bits_each=b,levels_each=2**b-1 if b else None,method=mode,
                   pump_range=rg,weak_program_residual=res,noisy_pair=relative(z,target),weight_pj=wp,freshW_fj=cost(1),same17_fj=cost(0),
                   optical_teeth=l*(2*n-1),pump_span_thz=((3*l-1)*n-2)*.025,physical_guides=k+1,compute_visits=sum(len(a) for a,_ in ps[0]),terminal_visits=3*l)
if __name__=='__main__':
    for n,k,l in [(48,2,2),(64,4,1)]:
        for seed in [101,261126,159]:
            for r in panel(n,k,l,seed,4.):print(json.dumps(r,allow_nan=False),flush=True)
