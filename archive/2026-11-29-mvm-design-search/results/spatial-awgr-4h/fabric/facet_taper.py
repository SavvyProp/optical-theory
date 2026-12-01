"""Two passes of the straight wide-facet taper, including the coating.

Propagate the full lateral field through a symmetric raised-cosine width
transition. The returning plane-wave components see the complex reflection
coefficient of the dielectric quarter-wave stack. Curvature is identically
zero. Outgoing radiation is absorbed along both transverse boundaries.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_banded
from facet_register import mode,shape,CENT,stack
from guide import materials,slab
HERE=Path(__file__).resolve().parent

def sim(lam,w0,w1,h,e,length,m,res=1024,tilt=.001):
    dx=32/res;xx=(np.arange(res)-res/2)*dx;ky=2*np.pi*np.fft.fftfreq(res,dx);k=2*np.pi/lam;high,low=materials(lam);ni=slab(lam,h,high,low,0)[0];no=slab(lam,h-e,high,low,0)[0];v=mode(lam,w0,h,e,m);psi=shape(xx,v[0],m%2).astype(complex);a=psi.copy();reference=np.vdot(psi,psi).real
    steps=max(1,round(length/1.0));dz=length/steps;u=(np.arange(steps)+.5)/steps;width=w0+(w1-w0)*np.sin(np.pi*u/2)**2;beta=k*v[0][0];off=1/(2*beta*dx**2);dv=k*k*(ni**2-no**2)/(2*beta);base=(k*k*no*no-beta*beta)/(2*beta)-2*off;edge=np.exp(-.2*dz*np.maximum(0,(abs(xx)-12)/4)**2)
    ab=np.zeros((3,res),complex);ab[0,1:]=-.5j*dz*off;ab[2,:-1]=-.5j*dz*off
    for passnum in range(2):
        for w in (width if passnum==0 else width[::-1]):
            fill=np.clip((w/2-abs(xx))/dx+.5,0,1);diag=base+dv*fill;ab[1]=1-.5j*dz*diag;a=a*edge;rhs=(1+.5j*dz*diag)*a;rhs[:-1]+=.5j*dz*off*a[1:];rhs[1:]+=.5j*dz*off*a[:-1];a=solve_banded((1,1),ab,rhs,check_finite=False,overwrite_b=True)*edge
        if passnum==0:
            good=abs(ky)<.985*ni*k;r=np.zeros_like(a);r[good]=stack(lam,ky[good],ni,12,'TE');a=np.fft.ifft(np.fft.fft(a)*r)*np.exp(2j*ni*k*xx*np.sin(tilt))
    amp=np.vdot(psi,a)/reference;ret=np.vdot(a,a).real/reference;o=1-m;other=shape(xx,mode(lam,w0,h,e,o)[0],o%2);cross=np.vdot(other,a)/np.sqrt(reference*np.vdot(other,other).real)
    return dict(two_way_same_mode_mirror_and_taper_dB=float(-20*np.log10(abs(amp))),total_reflected_guided_plane_power=float(ret),return_into_other_occupied_mode_power=float(abs(cross)**2),return_into_other_occupied_mode_field=[float(cross.real),float(cross.imag)],other_modes_and_radiation_fraction=float(max(0.,ret-abs(amp)**2)),phase_rad=float(np.angle(amp)))

if __name__=='__main__':
    rows=[]
    for length in (100.,200.,350.,650.):
        for nu in (0.,-.7875,.7875,-4.,4.):
            for m in (0,1):
                for w in (2.6,4.,6.):
                    r=sim(299.792458/(CENT+nu),2.6,w,.8,.28,length,m);rows.append(dict(length_um=length,width_um=w,detuning_THz=nu,mode=m,**r))
        (HERE/'facet-taper-two-pass.json').write_text(json.dumps(rows,separators=(',',':'))+'\n');print(length,len(rows),flush=True)
