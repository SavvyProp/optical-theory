"""Observe the light between the three-word records at the shared converter."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import shared_output
from complex_mvm import complex_normal
from guide_search import save
from system_run import Design,Simulation,propagate


def audit(d,sim):
    if not d.share_output:raise ValueError('This diagnostic needs a common output bus.')
    rng=np.random.default_rng(sim.seed);n=d.size
    matrices=[complex_normal(rng,(n,n))/np.sqrt(n) for _ in range(sim.stages)]
    x=complex_normal(rng,(sim.calls,n))
    capture=shared_output.capture;cut=shared_output.cut;gaps=[]
    def observe(parts,port,design,s,fs,route):
        fold=port.teeth//design.rows
        slot=round(route['slot_ps']*fs/port.word_ps)
        centers=(np.arange(port.rails)*fold+fold-1)*slot
        inspected=False
        def view(bus,start,length):
            nonlocal inspected
            if not inspected:
                count=bus.shape[-1];keep=np.zeros(count,dtype=bool)
                for center in centers:keep[(center+np.arange(-fs,2*fs))%count]=True
                gaps.append(np.sum(abs(bus[:,~keep])**2,axis=-1)/fs)
                inspected=True
            return cut(bus,start,length)
        with patch.object(shared_output,'cut',view):return capture(parts,port,design,s,fs,route)
    with patch.object(shared_output,'capture',observe):result,_,_=propagate(matrices,x,d,sim,rng=rng)
    target=x
    for matrix,gap,stage in zip(matrices,gaps,result['stages']):
        target=target@matrix.T
        if d.conjugate_output:target=target.conj()
        relative=gap/np.sum(abs(target)**2,axis=-1)
        stage['full_issue']['pre_converter_gap_energy_relative_to_ideal']=relative.tolist()
        stage['full_issue']['worst_passive_gap_field_bound']=float(np.sqrt(np.max(relative)))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--design',required=True);p.add_argument('--simulation',required=True)
    p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    save(a.out,audit(Design(**json.loads(a.design)),Simulation(**json.loads(a.simulation))))
