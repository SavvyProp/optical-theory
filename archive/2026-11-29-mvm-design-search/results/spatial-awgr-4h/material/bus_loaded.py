"""Test shortlisted native AWGR circuits with a finite, lossy, material-priced interaction."""
from dataclasses import asdict
from datetime import datetime,timezone
from functools import partial
import json
import math
import sys
import warnings
from unittest.mock import patch
import numpy as np
from bus_material import HERE,ModalCoupon, Coupon, walks,cold,strength,pump_profile
sys.path.insert(0,str(HERE.parent/'fabric'))
import banked_star as bank
from bank_holdouts import setup
from bank_geometry import V_MM_PER_PS

class MaterialBanks(bank.NativeBanks):
    def __init__(self,c,w,device,*,coupon):
        self.coupon=d=coupon;j=d.segments
        tp,ti=walks(d);native_db,_=cold(d)
        scenario=dict(c,lap_db=c['lap_db']+native_db,idler_db=c['idler_db']+native_db,
                    port_db=c['port_db']+native_db,walk_ps=tp/j,idler_walk_ps=ti/j,slope=strength(d,25.),
                    distributed=True,model_fit=0)
        super().__init__(scenario,w,device)
        # The compiler used the full small-signal cold loss. Apply it inside
        # the guide, as opposed to charging it a second time on the return.
        self.port=10**(-c['port_db']/40);self.ds=10**(-c['lap_db']/20);self.di=10**(-c['idler_db']/20)
        mean=np.mean(pump_profile(d))
        self.pumps=[p/mean for p in self.pumps]
        if np.max([np.max(abs(p)) for p in self.pumps])>2.5:
            raise ValueError('At least one pump exceeds the weak-compiler operating range.')
        self.native_half=10**(-d.native_db_cm*d.length_mm/10/(40*j))
        self.high_half=10**(-d.high_db_cm*d.length_mm/10/(40*j))
        self.link_n=10**(-d.reset_native_db/20);self.link_h=10**(-d.reset_high_db/20)
        self.facet_half=10**(-getattr(d,'native_mux_db',0.)/40)
        mid=(self.f-1)/2
        self.reset_i=np.exp(-2j*np.pi*(self.freq-mid)*c['pitch']/1000*(ti/j)*d.reset_fraction_error)
        self.reset_h=np.exp(1j*d.reset_phase_rad-2j*np.pi*(self.freq-2*mid)*c['pitch']/1000*(tp/j)*d.reset_fraction_error)
    def one_mix(self,s,i,p):
        j=self.coupon.segments
        s*=self.facet_half;i*=self.facet_half
        def shift(x,f):x[:]=np.fft.ifft(np.fft.fft(x,axis=-1)*f,axis=-1)
        for k in range(j):
            s*=self.native_half/j;i*=self.native_half/j;p*=self.high_half/j
            super().one_mix(s,i,p)
            s*=self.native_half*j;i*=self.native_half*j;p*=self.high_half*j
            if k+1<j:
                s*=self.link_n;i*=self.link_n;p*=self.link_h
                if self.coupon.reset_fraction_error or self.coupon.reset_phase_rad:
                    shift(i,self.reset_i);shift(p,self.reset_h)
        s*=self.facet_half;i*=self.facet_half

def runrow(doc,case,profile,seed,calls,gain,rank=0):
    name=doc['source']['architecture'];g=doc['source']['local_sorter_radix'];c,geometry=setup(name,profile)
    c['partial']=g;h=c['banks'];m=c['m'];c['gain_db']=gain
    # Only use the fixed physical sorter and placement already audited in setup().
    if geometry['g']!=g:raise ValueError('The chosen physical sorter does not match the dimensioned circuit.')
    c.update(device_seed=16631+seed%19997,slices=4,reads=96)
    candidate=doc['finalists'][rank];cd=candidate['coupon']
    coupon=ModalCoupon(**cd) if 'ng_high' in cd else Coupon(**cd)
    if candidate.get('exact_vs_linear_max_amplitude',0.)>.18 or candidate.get('unwanted_SH_field_upper',0.)>.10:
        raise ValueError('Parasitic/dispersion screening rejected the sampled scalar mode.')
    tp,ti=walks(coupon);j=coupon.segments;links=j-1
    total=coupon.length_mm+links*(.7+max(abs(tp),abs(ti),abs(tp-ti))*V_MM_PER_PS/j)
    limit=c['clock_ps']*V_MM_PER_PS-c['gate_length']-1.8-3.
    if total>limit:raise ValueError('Coupon and reset cells exceed the allowed path per visit.')
    with patch.object(bank,'NativeBanks',partial(MaterialBanks,coupon=coupon)):
        r=bank.replay(c,seed,calls,1)
    # The routing model allocates a 5 mm PPLN slot and its full return length.
    # A changed guide or reset count requires a new floorplan before promotion.
    r.update(coupon=cd,geometry_index=candidate['geometry_index'],base_geometry=geometry,
             physical_active_and_reset_path_mm=total,includes_new_floorplan=False)
    return r

def main():
    p=HERE/'bus-loaded.jsonl';done={(r['name'],r['profile'],r['material'],r['seed'],r['calls'],r['gain']) for r in map(json.loads,p.open())} if p.exists() else set()
    cards=json.loads((HERE/'bus-material.json').read_text())
    with p.open('a',buffering=1) as fp:
        for calls,seeds in [(6,[38371]),(96,[183727,351907])]:
            for seed in seeds:
                for name in ('one-64','two-64','one-128','two-128','one-256'):
                    for material in ('TE01-optimistic','type-II-projected','TE01-moderate','type-II-measured-loss','TE01-mux-stress'):
                        for profile in (['locked','measured-ported'] if calls==6 else ['locked']):
                            if calls>6 and (material in ('type-II-measured-loss','TE01-mux-stress') or name=='one-256'):continue
                            for gain in ([26.5,28.5] if calls==6 else [27.7]):
                                key=(name,profile,material,seed,calls,gain);dk=name+'-g2-i0-'+material
                                if dk not in cards or key in done:continue
                                r=dict(name=name,profile=profile,material=material,seed=seed,calls=calls,gain=gain)
                                try:
                                    with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                                        warnings.simplefilter('ignore',RuntimeWarning);res=runrow(cards[dk],name,profile,seed,calls,gain)
                                    json.dumps(res,allow_nan=False);r.update(result=res)
                                except (ValueError,ArithmeticError,KeyError) as exc:r.update(failure=str(exc))
                                r['utc']=datetime.now(timezone.utc).isoformat()
                                fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
