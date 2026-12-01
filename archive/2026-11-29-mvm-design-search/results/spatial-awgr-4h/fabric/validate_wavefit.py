"""Compare analytic Born operator against an actual three-wave finite difference."""
from pathlib import Path
from functools import partial
import json
import numpy as np
from stationary_run import setup
from stationary_material import StationaryMaterial
from banked_star import NativeBanks
from wavefit import BlockBorn
from bus_material import ModalCoupon
HERE=Path(__file__).resolve().parent
def test(h,L,F,g,material=None):
    rg=np.random.default_rng(821799);d=F*.001
    c,geo=setup(h,L,F,g,25.,'locked',opts=dict(wavefit_material_points=7,fit_steps=0,native_window_ps=1.5,
        shape_output_shutter=True,native_window_floor=.6,return_signal_gdd_ps2=.002,return_idler_gdd_ps2=-.0007,
        return_jitter_fs=0.,source_vacuum=False,noise=False,lap_phase=0.,facet_jitter=0.,isolation_db=300.,terminal_s_leak_db=300.,bright=100.,sat_pj=1e10,
        slices=8,output_shutter_ps=.40,physical_final_return=True))
    q=np.zeros((h*F,h*F));kind=NativeBanks if material is None else partial(StationaryMaterial,coupon=material)
    op=kind(c,q,18371);op.pumps=np.asarray(op.pumps);bl=BlockBorn(op,0,0);u=rg.normal(size=(op.passes,L,op.FS))+1j*rg.normal(size=(op.passes,L,op.FS))
    dp=bl.project(u);x=np.zeros((F,h*F));x[:,:F]=np.eye(F);z=op.encode(x);rng=np.random.default_rng(13)
    eps=1e-4;vals=[]
    for sign in (-1,1):
        op.pumps[:]=0;op.pumps[:,bl.sites,op.sl]=sign*eps*dp
        raw,_,_=op.flow(z,None,None,rng,True);_,clean,*_=op.amplifier(raw,np.full((F,h),np.log(op.gain)),rng);vals.append(clean[:,0])
    ex=(vals[1]-vals[0])/(2*eps);born=bl.forward(dp);rel=np.linalg.norm(ex-born)/np.linalg.norm(ex)
    factor=np.vdot(born,ex)/np.vdot(born,born)
    return dict(H=h,L=L,F=F,material=material is not None,relative_error=float(rel),complex_scale=[float(factor.real),float(factor.imag)])
if __name__=='__main__':
    docs=json.load((HERE/'joint-wide-guards.json').open());d=ModalCoupon(**docs['2-2-64-25-TE01-optimistic']['finalists'][0]['coupon'])
    result=[test(1,2,16,1),test(2,2,24,2),test(2,4,32,1),test(2,2,24,2,d),test(2,4,32,2,d)]
    (HERE/'wavefit-nonlinear-derivative-checks.json').write_text(json.dumps(result,indent=1)+'\n');print(result)
