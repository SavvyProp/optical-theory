"""Energy envelope for a legal row-unit rank-one matrix on an aligned input."""
import json,math
from weak import HERE,HPJ

def run():
    out=[]
    for card in json.loads((HERE/'frozen-candidates.json').read_text())['candidates']:
        c=card['config'];m=c['modes'];n=m*c['teeth']*(2 if card['front'] else 1);B=c['bright'];E=B*HPJ
        G=10**(min(c['cap_db'],c['gain_db']+c['trim_db'])/10);S=c['sat_pj']
        rows=[]
        for name,required in [('typical row-unit random dense',n*E),('one row-unit identical-row W aligned to all-ones x',n*n*E)]:
            y=required/m;_in=y/G;out_so=S*math.log1p(G*math.expm1(_in/S))*m
            rows.append(dict(matrix=name,required_native_output_pJ=required,would_be_linear_input_pJ_for_all_outputs=required/G,
                             post_SOA_energy_pJ=out_so,gain_deficit_db_at_that_linear_input=10*math.log10(out_so/required)))
        out.append(dict(card=card['id'],n=n,photons_per_real_coordinate=B,cases=rows,nominal_two_rail_carrier_equivalent_pJ=m*S*math.log(G),
                    note='Isolates Frantz–Nodvik saturation with equal rail loading, ideal fields and a fixed small-signal program. Actual nonlinear banks, noise, coherent waveform and extreme output modes require loaded tests.'))
    (HERE/'legal-matrix-dynamic-range.json').write_text(json.dumps(out,indent=1)+'\n')
    return out
if __name__=='__main__':print([(z['card'],z['cases'][1]['gain_deficit_db_at_that_linear_input']) for z in run()])
