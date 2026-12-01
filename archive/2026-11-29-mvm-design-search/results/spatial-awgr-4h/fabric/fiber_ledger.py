"""Optimize the external passive return against physically compiled pump fields.

Computes absolute cold-fill and coherent top-up wall energy for each matrix,
including the actual spectral Gram overlap of the used PPLN pump, fiber
dispersion, optional bypass tap and corrected loop phase. The result is a
mean-residual bound; full packet replays exercise independent per-vector noise.
"""
from pathlib import Path
import argparse,json
import numpy as np
from stationary_material import StationaryMaterial
from bus_material import ModalCoupon
from banked_star import make_w
from pump_return import optimum
HERE=Path(__file__).resolve().parent

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='physical-fiber-ledger');ap.add_argument('--source',default='material-128-validation-96');ap.add_argument('--first',type=int,default=1);a=ap.parse_args()
    rr=[x for l in (HERE/(a.source+'.jsonl')).open() for x in [json.loads(l)] if 'result' in x][:a.first];out=[]
    for row in rr:
      res=row['result'];s=res['seed'];rrg=np.random.default_rng(s);c=res['config'];n=res['n'];Ws=[make_w(rrg,n,'dense') for _ in range(2)]
      for layer,w in enumerate(Ws):
        op=StationaryMaterial(c,w,c['device_seed']+layer,coupon=ModalCoupon(**row['coupon']))
        rg=np.random.default_rng(136091);ret=[]
        for k in range(4):
            vec=rg.uniform(-np.sqrt(3),np.sqrt(3),(4,n));field=op.encode(vec);_,z,_=op.flow(field,None,None,rg,True);ret.append(z)
        mask=np.array(op.pumps);used=np.mean(ret,axis=0);keys=tuple(range(mask.ndim));den=float(np.vdot(mask,mask).real)
        P=den/(op.FS*op.slope);soa=res['layers'][layer]['soa_pj']+res['layers'][layer]['ase_pj']
        wf=2*np.pi*c['pitch']/1000*(op.freq-(op.f-1));fiber=.000299792458/1.47*max(0.,c['issue_ps']-45.)
        for reads in [1,16,64,96,384,2048]:
         for dB in [0.,.7,1.08,1.8,2.3,3.2]:
          for carbon,comp,comp_db in [('ideal-flat',1.,0.),('bare-silica',0.,0.),('half-corrected',.5,.23),('90pct-corrected',.9,.50)]:
           h=np.exp(-.5j*wf**2*(fiber/1000*40*(1-comp)));att=10**(-(dB+comp_db)/20)
           for tap in [1.,.50,.25]:
             # All paths traverse the common fiber/facets. Bypass avoids only
             # the in-guide propagation and data-dependent three-wave transfer.
             z=np.fft.ifft(np.fft.fft((1-tap)*mask+tap*used,axis=-1)*h,axis=-1)*att
             overlap=abs(np.vdot(mask,z))/den;pwr=float(np.vdot(z,z).real/den);u=optimum(overlap,pwr,reads)
             if reads==1:total=P/.25;hot=None;cold=total
             else:
                cold=P/.25/(tap*(1-u*u));hot=cold*(1-2*u*overlap+u*u*pwr);total=(cold+(reads-1)*hot)/reads
             out.append(dict(source=a.source,seed=s,layer=layer+1,n=n,reads=reads,common_loop_dB=dB,compensation_regime=carbon,extra_compensation_dB=comp_db,
                 fiber_m=fiber,retained_GDD_ps2=fiber/1000*40*(1-comp),tap_power=tap,amplitude_recoupling=u,
                 normalized_return_overlap=float(overlap),normalized_return_power=pwr,cold_pump_pJ=cold,hot_pump_pJ=hot,mean_pump_pJ=total,
                 SOA_and_ASE_electric_pJ=soa,conditional_core_fJ_MAC=(total+soa)*1000/n**2))
        (HERE/(a.name+'.json')).write_text(json.dumps(out,separators=(',',':'))+'\n')
        print('stage',layer+1,'rows',len(out),'direct pJ optical',round(P,2),flush=True)
if __name__=='__main__':run()
