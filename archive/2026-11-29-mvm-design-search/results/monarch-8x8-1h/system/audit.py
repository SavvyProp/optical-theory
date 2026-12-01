"""Check the recorded numerical artifacts, links and complete-basis assertions."""
import ast,csv,gzip,json,math,re
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree
HERE=Path(__file__).resolve().parent;OUT=HERE.parent;ROOT=HERE.parents[2]

def check():
    for p in OUT.rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for p in OUT.rglob('*.json'):json.loads(p.read_text(),parse_constant=fail_number)
    for p in OUT.rglob('*.svg'):ElementTree.parse(p)
    docs=list(OUT.rglob('*.md'))+list((ROOT/'design/spatial-dfg64').glob('*.md'))
    broken=[]
    for p in docs:
        for raw in re.findall(r'\]\(([^)\s]+)\)',p.read_text()):
            url=unquote(raw.strip('<>').split('#')[0])
            if url and not re.match(r'[a-zA-Z]+:',url) and not (p.parent/url).exists():broken.append((str(p),url))
    if broken:raise ValueError(broken)
    rows=json.loads((HERE/'capacity.json').read_text())
    assert all(r['first_order_basis_max_abs']<1e-12 and r['outside_native_max_abs']<1e-12 and abs(r['sum_program_optical_energy_relative_to_W']-1)<1e-12 for r in rows)
    core=json.loads((OUT/'holdout-summary.json').read_text())['spatial']
    assert core['full 8-way input, design target']['matrix_pairs']==3
    assert core['full 8-way input, design target']['fj_per_mac'][1]<6.4
    for k,r in core.items():
        assert r['vectors_per_matrix']==192,k
        assert r['fj_per_mac'][0]>0 and r['full_rms'][0]>0
    print(f'{len(docs)} study documents linked, {len(core)} physical holdout settings audited, {len(rows)} exact width checks passed.')

def fail_number(x):raise ValueError(f'Nonfinite number {x}')
if __name__=='__main__':check()
