"""Meter the two passive native returns of an existing design without changing fields or random draws."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import replay


class Observed(replay.Array):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.rec['passive_site_probe']=[dict(pj_by_visit=[0.]*(self.passes-1),count_by_visit=[0]*(self.passes-1),
                                              max_packet_pj=0.) for _ in range(2)]

    def flow(self,*args,**kw):
        self.return_calls=0
        result=super().flow(*args,**kw)
        if self.return_calls!=2*self.passes:
            raise ArithmeticError('Return opportunities changed.')
        return result

    def passive_return(self,field,arm,amplitude,training):
        t,which=divmod(self.return_calls,2)
        self.return_calls+=1
        if arm!=which:
            raise ArithmeticError('Unexpected arm order.')
        if not training and t<self.passes-1:
            # Passive site's downstream plane, immediately before the next guide.
            e=np.sum(abs(field)**2,axis=-1)*amplitude**2*replay.HPJ*self.bright/(self.FS*self.norm**2)
            m=self.rec['passive_site_probe'][arm]
            # Replay adds the vacuum of this guide and return at passive_return.
            # Subtract only the part of the original half-photon baseline that
            # survived to this side of that pending loss-port injection.
            vacuum=.5*field.shape[-1]*replay.HPJ*amplitude**2*self.guide_power[arm]
            m['subtracted_symmetric_order_vacuum_pj_per_packet']=vacuum
            e-=vacuum
            m['pj_by_visit'][t]+=float(e.sum())
            m['count_by_visit'][t]+=int(e.size)
            m['max_packet_pj']=max(m['max_packet_pj'],float(e.max()))
        return super().passive_return(field,arm,amplitude,training)


def run(options):
    with patch.object(replay,'Array',Observed):
        d=replay.run(options)
    result=dict(status=d['status'],settings=d['settings'],issue_ns=d['issue_ns'],stages=[])
    for stage in d['stages']:
        arms={}
        for name,m in zip(('signal','partial'),stage['raw_meter']['passive_site_probe']):
            e=[v/c for v,c in zip(m['pj_by_visit'],m['count_by_visit'])]
            arms[name]=dict(mean_packet_pj_by_visit=e,max_packet_pj=m['max_packet_pj'],
                subtracted_symmetric_order_vacuum_pj_per_packet=m['subtracted_symmetric_order_vacuum_pj_per_packet'],
                time_average_mw_per_site=sum(e)/d['issue_ns'],first_opportunity_equivalent_mw=e[0]/.100,
                count_per_visit=m['count_by_visit'])
        result['stages'].append(dict(arms=arms,rms=stage['whole_record_rms'],fj_mac=stage['fj_mac']))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();result=run(json.loads(args.config.read_text())['optical'])
    tmp=args.out.with_suffix('.part');tmp.write_text(json.dumps(result,indent=1)+'\n');tmp.replace(args.out)
