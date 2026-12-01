"""Dimensionless, input-referred field error for near-null and adversarial outputs."""
import json
import numpy as np
from tile_packet import HERE
from independent_holdouts import specs


def main():
    CS={s[0]:s[1] for s in specs()};rows=[]
    for row in map(json.loads,(HERE/'directional-audit.jsonl').open()):
        if 'failed' in row:continue
        c=CS[row['case']];F=c['samples'];k=c['k'];edge=c.get('native_edge_ps',1.5)*c.get('pitch',25.)/1000;t=(np.arange(F)+.5)/F
        e=np.sin(np.pi/2*np.minimum(1.,np.minimum(t,1-t)/edge));e/=np.mean(e*e)**.5;V=np.exp(2j*np.pi*np.arange(k)[:,None]*np.arange(F)/F)*e
        eig=np.linalg.eigvalsh(V@V.conj().T/F);bound=np.sqrt(eig[-1]/eig[0]);z=dict(case=row['case'],kind=row['kind'],evidence_seed=row['seed'],native_gram_condition=eig[-1]/eig[0],panels={})
        for name,r in row['heldout_directions'].items():
            # E/||Q x|| = (E/||Q Wx||) (||Q Wx||/||Qx||), with both
            # Gram factors bounded by the native synthesis singular values.
            rat=r['full_field_rms']*r['requested_output_l2']/row['N']**.5
            z['panels'][name]=dict(full_error_referred_to_input_lower=float(rat/bound),upper=float(rat*bound),relative_output_rms=r['full_field_rms'],requested_output_gain=r['requested_output_l2']/np.sqrt(row['N']))
        rows.append(z)
    (HERE/'directional-input-bounds.json').write_text(json.dumps(rows,indent=1))
if __name__=='__main__':main()
