"""Two-wave low-field/high-pump DFG conjugation with real frequency separation.

The same low spatial mode contains both the original packet and its reflected
spectrum. The evolving high field contains the mono pump, data self-SHG, mirror
self-SHG and cross-products. Broad causal physical wavelength selectors feed
the two outputs to different time slots on the programmable spatial ring.
"""
import ctypes,hashlib,subprocess,tempfile,sys
from pathlib import Path
import numpy as np
from tile_packet import HERE,HPJ,band,group_delay
sys.path.insert(0,str(HERE.parent/'intermodal'))
from guide import mode,ng,shape,C,EPS0

src=HERE/'head_two.c';so=Path(tempfile.gettempdir())/('mvm-scalar-head-'+hashlib.sha256(src.read_bytes()).hexdigest()[:15]+'.so')
if not so.exists():
    with tempfile.NamedTemporaryFile(dir=so.parent,suffix='.so',delete=False) as a:
        tmp=Path(a.name)
    subprocess.run(['cc','-O3','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(so)
lib=ctypes.CDLL(str(so));ptr=np.ctypeslib.ndpointer(dtype=np.complex128,flags='C_CONTIGUOUS');kernel=lib.shg;kernel.argtypes=[ctypes.c_size_t,ptr,ptr,ctypes.c_int];kernel.restype=None

def dimensions(w,h,e,L,detune_THz):
    lm=1.54;lp=lm/2;omega=C/(lm*1e-6)/1e12;ls=C/((omega+detune_THz)*1e12)*1e6;li=C/((omega-detune_THz)*1e12)*1e6
    a,b,d=[mode(wave,w,h,e,0) for wave in [ls,li,lp]];x=np.linspace(-8,8,384);y=np.linspace(-3,3,192)
    def overlap(axis,field,stop):return np.trapezoid(np.prod([shape(axis,sol[field],0) for sol in [a,b,d]],axis=0)*(abs(axis)<=stop/2),axis)
    eta=2*(2*np.pi*C/(lp*1e-6))**2*(25e-12*2/np.pi)**2*(overlap(x,0,w)*overlap(y,1,h))**2*1e12/(a[0][0]*b[0][0]*d[0][0]*EPS0*C**3)*1e-4
    q=2*np.pi*(d[0][0]/lp-a[0][0]/ls-b[0][0]/li)
    return dict(width_um=w,height_um=h,etch_um=e,length_mm=L,signal_lam_um=ls,idler_lam_um=li,pump_lam_um=lp,eta_Wcm2=eta,ng_s=ng(ls,w,h,e,0),ng_i=ng(li,w,h,e,0),ng_p=ng(lp,w,h,e,0),
        period_um=2*np.pi/abs(q),Q_um=q,mean_low_lam_um=lm,detuning_THz=detune_THz)

def prepare(o):
    c=o.c;F=o.fs;B=c['head_geom'];w=B['width_um'];h=B['height_um'];etch=B['etch_um'];L=B['length_mm'];nu=C/(B['mean_low_lam_um']*1e-6)/1e12;orbit=c['pitch']/1000
    axis=np.fft.fftfreq(3*F)*F;low=nu+axis*orbit;high=2*nu+axis*orbit;vref=ng(B['mean_low_lam_um'],w,h,etch,0)
    def beta(f):
        lam=C/(f*1e12)*1e6;return np.array([2*np.pi*mode(float(x),w,h,etch,0)[0][0]/x for x in np.atleast_1d(lam)])
    b0=beta(np.array([nu]))[0];hx=(beta(high)-2*b0-B['Q_um']-2*np.pi*vref*(high-2*nu)*1e6/C)*L*1000
    lx=(beta(low)-b0-2*np.pi*vref*(low-nu)*1e6/C)*L*1000
    # Splitting a *programmed* high pulse before/following the section by
    # half its first-order centroid walk centers the finite interaction.
    center=(B['ng_p']-vref)*L/.299792458;N=c.get('head_split_steps',4)
    o.scalar_low=np.exp(1j*lx/(2*N))*o.pre_tau**(.5/N);o.scalar_high=np.exp(1j*hx/(2*N))*o.pump_tau**(.5/N)
    o.center_high=np.exp(-1j*np.pi*axis*orbit*center)
    # Preserve a physical carrier group correction. Higher dispersion stays
    # in the propagation; no compensating arbitrary spectrum is added.
    g=c['image_gap_bins'];fm=o.fmax;wc=c.get('head_lobe_margin',1.5)+fm/2;center_f=(g+fm)/2;order=c.get('head_diplexer_order',6)
    lo=band(axis-center_f,1,wc,order,group_delay(wc,order));hi=band(axis+center_f,1,wc,order,group_delay(wc,order));unit=np.sqrt(np.maximum(1.,abs(lo)**2+abs(hi)**2))
    # One fixed attenuation suffices to make the two-port output passive.
    peak=np.max(unit);o.lobe_direct=lo/peak;o.lobe_image=hi/peak;o.scalar_car=np.exp(1j*np.pi*g*np.arange(F)/F)
    o.scalar_geo=dict(peak_logical_norm=float(peak),measured_or_projected='scalar EIM and normalized overlap, selected-mode model',**B)

def image(o,raw,rng,training):
    if not hasattr(o,'scalar_low'):prepare(o)
    c=o.c;F=o.fs;m=o.m;v=len(raw);sl=slice(F,2*F);T=c['image_lifetime'];it=o.counter%T;key=it%len(o.image_returns);cold=training or it<len(o.image_returns) or o.image_returns[key] is None
    r=c.get('image_coupler',.85);rho=r*10**(-c.get('image_return_db',1.08)/20);p0=o.mono;drive=p0 if cold else p0-rho*o.pump_tau*p0*np.sqrt(1-c.get('head_assumed_depletion',0.))
    from conjugate_linear import return_phase
    p=np.full((v,m,F),p0,dtype=complex) if cold else np.broadcast_to(drive+rho*o.image_returns[key]*np.exp(1j*return_phase(o,rng,v,m)),(v,m,F)).copy()
    before=float(np.mean(abs(p)**2));cost=float(m*drive**2/(o.image_slope*.25*(1-r*r if T>1 else 1.)))
    data=o.image_ingress(raw) if hasattr(o,'image_ingress') else __import__('tile_packet').Tile.input(o,raw);s=data*o.rescale*o.scalar_car
    if not training and c.get('image_vacuum',True):
        ix=np.where((o.axis<=-c['image_gap_bins']/2+2)&(o.axis>=-c['image_gap_bins']/2-o.fmax-2))[0];a=np.zeros_like(s);nn=len(ix);a[:,:,ix]=np.sqrt(o.image_slope*HPJ/2)*(rng.normal(size=(v,m,nn))+1j*rng.normal(size=(v,m,nn)));s+=np.fft.ifft(a,axis=-1)*F
    E=np.zeros((v,m,3*F),complex);P=np.zeros_like(E);E[:,:,sl]=s;P[:,:,sl]=p;P=o.filt(P,o.center_high)
    N=c.get('head_split_steps',4);nrk=c.get('image_rk_steps',3)
    for _ in range(N):
        E=np.ascontiguousarray(o.filt(E,o.scalar_low)/N);P=np.ascontiguousarray(o.filt(P,o.scalar_high)/N);kernel(E.size,E,P,nrk);E=o.filt(E,o.scalar_low)*N;P=o.filt(P,o.scalar_high)*N
    p=o.filt(P,o.center_high)[:,:,sl];spec=np.fft.fft(E,axis=-1)
    sig=np.fft.ifft(spec*o.lobe_direct,axis=-1)[:,:,sl]*o.scalar_car.conj();idl=np.fft.ifft(spec*o.lobe_image,axis=-1)[:,:,sl]*o.scalar_car
    if not training:
        ret=p.mean(axis=-1,keepdims=True);o.image_returns[key]=ret;o.counter+=1;o.head_history=getattr(o,'head_history',[]);o.head_history.append((before,float(np.mean(abs(p)**2)),float(np.mean(abs(ret)**2)),o.pump_tau,cost))
    return sig/o.rescale,o.bridge*idl/o.rescale,cost
