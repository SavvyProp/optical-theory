"""Paired-core material coupon: detune the common high supermode only."""
import json
from type0_echo import HERE,panel
with (HERE/'parity.jsonl').open('w') as dst:
    for pr in ('flat','fit-0','qpm12'):
        for k in (0,2,5,9,14):
            for kind in ('dense','identity','null'):
                c=dict(profile=pr,kind=kind,pitch=25.,ns=256,mult=5,hops=.15,
                    port_db=1.4,common_mismatch_cycles=k,phase_error=.002)
                dst.write(json.dumps(panel(c))+'\n');dst.flush()
