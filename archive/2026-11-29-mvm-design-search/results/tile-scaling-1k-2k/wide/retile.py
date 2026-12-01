"""Price an existing common modal return at a different sorting radix and visit count."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'spatial-awgr-4h'/'fabric'))
from joint_coupon_search import weak_cost
from stationary_material import ModalCoupon

def retile(path,radix,out):
    d=json.loads(path.read_text())
    f=d['teeth']
    if f%radix:raise ValueError('Incomplete temporal Fourier basis')
    d['visits']=v=f//radix
    coupon=ModalCoupon(**d['card']['coupon'])
    mean,peak=weak_cost(f,d['pitch'],v,coupon,d['return'],full=True)
    c=d['card']
    c['net_after_native_visits_slope_per_pJ']=c['raw_uniform_slope_per_pJ']*10**(-v*c['native_guide_db_per_visit']/10)
    d['dispersive_mean_cost']=mean
    d['dispersive_worst_inverse_column_power']=peak
    for k in ('passively_derated_physical_slope_per_pj','effective_uniform_dispersive_slope_per_pj'):
        d.pop(k,None)
    d['source_return']=path.name
    d['retile_comment']='Same F, pitch, total lap, gate and relative modal delay, new temporal-train length. Published inverse cost uses the native-band polynomial. Full replay expands the phase over guarded exterior idlers.'
    out.write_text(json.dumps(d,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('card',type=Path)
    p.add_argument('radix',type=int)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    retile(a.card,a.radix,a.output)
