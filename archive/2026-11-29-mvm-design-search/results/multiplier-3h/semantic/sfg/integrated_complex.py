import json
from integrated_native import case
for n,k,l,tm,db,b in [(48,2,2,4,25,100000),(72,6,1,2,27,150000)]:
    for seed in [101,159,261126]:
        for prof,inp,sl,margin in [('complex','complex_iq',4.,0.),('complex','complex_iq',4.,.15),('complex','complex_phase',4.,.15),
                                  ('dense','complex_iq',4.,.15),('complex','complex_iq',1.,.15)]:
            r=case(n,k,l,tm,db,b,sl,.65,.03,40.,.03,seed,prof,10.,db+3,3.01,True,gain_margin_db=margin,input_profile=inp)
            r['MAC_convention']='One complex weight-times-amplitude accumulation per physical matrix entry; no factor of four real MAC credit.'
            print(json.dumps(r,allow_nan=False),flush=True)
