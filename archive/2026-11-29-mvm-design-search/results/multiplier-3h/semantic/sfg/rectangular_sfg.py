"""Direct arbitrary rectangular full cross-term SFG without dimension padding."""
import argparse,json
from math import pi,sqrt,ceil
import numpy as np
from packed_lanes import tap_guard
from serial_terminal import design as terminal
from inverse_program import relative,COUPLING,PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,sampled_noise
from grouped_circular_stress import to_time,depleted
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def layout(w,k,l,g):
    m,n=w.shape;outix=np.arange(m);inix=np.arange(n);fold=ceil((n+m-1)/m)
    table=w[(outix[:,None]+inix)%m,inix]
    four=np.fft.ifft(table,axis=1).T
    buckets=np.array_split(inix,k*l);banks=[]
    for a in range(k):
        slices=buckets[a*l:(a+1)*l];length=max(map(len,slices));offsets=np.arange(l)*fold*m
        seq=np.zeros((length,offsets[-1]+m),complex);ends=[]
        for off,sub in zip(offsets,slices):
            end=sub[-1];ends.append(end);slots=np.arange(length-len(sub),length)
            invloss=10**((.4*slots+.5*(length-1-slots))/20)
            phases=np.exp(2j*pi*np.outer(sub,outix+off)/n)
            seq[slots,off:off+m]=four[sub]*phases*invloss[:,None]*sqrt(fold*l)*k/(sqrt(g*4)*COUPLING)
        banks.append((seq,offsets,ends))
    return banks
def run(p,x,m,g,mode,guard=True,coeff=None,bright=PORT_PHOTONS,up=24):
    n=x.shape[-1];k=len(p);l=len(p[0][1]);f=ceil((m+n-1)/m);rawlen=m+n-1;cap=int(p[0][1][-1])+rawlen
    up=max(up,ceil((2*cap+4*n)/n));ns=n*up;h=max(len(u) for u,_,_ in p)-1
    inp=to_time(x,ns)*sqrt(bright/k)
    if guard:inp=tap_guard(inp,h,up,1.5,0.,.3)
    y=np.zeros((len(x),m),complex);opt=0
    for seq,offsets,ends in p:
        dat=inp.copy();idl=np.zeros_like(dat)
        for j,tones in enumerate(seq):
            q=to_time(tones,ns)
            if guard:q=np.r_[q,q[:h*up]]
            opt+=np.sum(abs(q)**2)/ns*PUMP_PHOTON_FJ/1000
            if mode=='depleted':dat,idl=depleted(dat,q,idl,4.,12)
            elif mode=='rotation':
                z=2*COUPLING*abs(q);u=2*COUPLING*q*np.sinc(z/pi)
                dat,idl=np.cos(z)*dat-u.conj()*idl,u*dat+np.cos(z)*idl
            else:idl+=2*COUPLING*dat*q
            if j+1<len(seq):
                dat*=10**(-.4/20)
                idl=(np.pad(idl[:,up:],((0,0),(0,up))) if guard else np.roll(idl,-up,axis=1))*10**(-.5/20)
        spec=np.fft.fft(idl[:,:ns],axis=1)/ns
        for q,(o,e) in enumerate(zip(offsets,ends)):
            phase=np.exp(-2j*pi*e*(o+np.arange(rawlen))/n)
            adjusted=spec[:,o:o+rawlen]*phase
            for z in range(f):
                v=adjusted[:,z*m:(z+1)*m];wt=1 if coeff is None else coeff[q*f+z]
                y[:,:v.shape[1]]+=wt*v
    return y*sqrt(g/(bright*k*l*f)),opt

def build(w,k,l,g,coeff,steps=12):
    m,n=w.shape;eye=np.eye(n);c=w.astype(complex).copy();hist=[];best=np.inf
    weak=run(layout(w,k,l,g),eye,m,g,'weak',False)[0].T
    np.testing.assert_allclose(weak,w,rtol=1e-9,atol=1e-9)
    for j in range(steps+1):
        p=layout(c,k,l,g);a=run(p,eye,m,g,'rotation',True,coeff)[0].T
        e=relative(a,w);hist.append(e)
        if e<best:best=e;win=p
        if e<1e-6 or e>best*2:break
        c=c+.85*(w-a)
    return win,min(hist),relative(weak,w)

def test(n,m,k,l,db,seed,bright,serial=True,cols=16):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n,m]));w=rng.normal(size=(m,n));v=rng.normal(size=(n,m))
    w/=np.linalg.norm(w,axis=1,keepdims=True);v/=np.linalg.norm(v,axis=1,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@w.T;u=t@v.T;gain=10**(db/10)
    def program(z):
        rows,columns=z.shape;b=ceil((rows+columns-1)/rows)*l
        if serial:
            pu,co=terminal(1,.65,3,.25,.08,.25,.3,groups=b);a=co.sum()/sqrt(b);var=co*sqrt(b)/a;opt=np.sum(pu*pu)/.032
        else:a=1;var=None;opt=0.
        g=gain*a*a
        p,err,werr=build(z,k,l,g,var)
        return p,var,g,opt,b,err,werr
    a,b=program(w),program(v)
    def forward(z,x,m):
        return run(z[0],x,m,z[2],'depleted',True,z[1],bright)
    y,wp=forward(a,x,m);zc=forward(b,y,n)[0];nr=np.random.default_rng(seed+731);r=sqrt(PORT_PHOTONS/bright)
    yn=y+r*sampled_noise(nr,y.shape,gain);z=forward(b,yn,n)[0]+r*sampled_noise(nr,zc.shape,gain)
    amp=m*bright*PHOTON_PJ*(1-1/gain)/SOA
    def charge(change):
        events=(MVMCall(i,n*m,amp,(PumpRead('W',i if change else 0,wp,.99),PumpRead('term',0,a[3],1.))) for i in range(17))
        return evaluate(events,{'W':ReturnPath(.8),'term':ReturnPath(1.4)})
    fresh=charge(True);repeat=charge(False);vis=sum(len(s) for s,_,_ in a[0]);fold=a[4]//l
    return dict(n_inputs=n,m_outputs=m,next_matrix_shape=[n,m],branches=k,lanes=l,db=db,port_photons=bright,seed=seed,
                useful_real_macs=n*m,total_compute_visits=vis,macs_per_compute_transit=n*m/vis,active_weight_teeth=l*m,
                earliest_to_last_pump_slots=(l-1)*fold*m+m,raw_idler_span_slots=(l-1)*fold*m+n+m-1,
                idler_bands_in_native_assembly=a[4],serial_native_terminal=serial,terminal_additional_visits=(a[4]*3 if serial else 0),
                fixed_terminal_pump_pj=a[3],weight_pump_pj=wp,nominal_native_gain_db=0,
                weak_full_basis_errors=[a[6],b[6]],strong_full_basis_errors=[a[5],b[5]],single_deterministic=relative(y,t),
                expected_single=np.sqrt((np.sum(abs(y-t)**2)+y.size*(gain-1)/bright)/np.sum(abs(t)**2)),
                pair_deterministic=relative(zc,u),pair_noisy=relative(z,u),cold_fj=fresh['fresh_wall_fj_per_mac'],
                fresh_W_shared_terminal_fj=fresh['wall_fj_per_mac'],same17_fj=repeat['wall_fj_per_mac'])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=261126);ap.add_argument('--widths',nargs='+',default=['24x48','48x24','32x64','64x32','40x56','56x40','31x47','47x31'])
    ap.add_argument('--gains',nargs='+',type=float,default=[24,25]);ap.add_argument('--brights',nargs='+',type=int,default=[60000,100000]);ap.add_argument('--l',nargs='+',type=int,default=[2,3]);a=ap.parse_args()
    for pair in a.widths:
        n,m=map(int,pair.split('x'))
        for l in a.l:
            for g in a.gains:
                for bright in a.brights:
                    for term in [False,True]:
                        print(json.dumps(test(n,m,2,l,g,a.seed,bright,term),allow_nan=False),flush=True)
