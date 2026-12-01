"""Check the units, counting boundary and links in the published comparisons."""
import csv
import math
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent


def main():
    with (HERE/'optical-replays.csv').open() as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        n,h,l,f,g=(int(row[k]) for k in ('n','rails','guides_per_tile','physical_teeth','matrix_guides'))
        assert g==h*h*l and l<=8 and f%l==0
        assert 2*f+3<=516 and (2*f+2)*float(row['spacing_GHz'])<=6500+1e-8
        assert n<=h*f and n in (1024,2048)
        assert (HERE/row['evidence']).is_file()
        cost=sum(float(row[k]) for k in ('average_weight_pJ','average_output_restoration_pJ','average_switch_pJ'))
        mean_fj=(float(row['fJ_1'])+float(row['fJ_2']))/2
        assert math.isclose(mean_fj,cost*1000/(n*n),rel_tol=1e-8),row['evidence']
        tops=float(row['timing_TOPS']); ns=float(row['nanoseconds_between_vectors'])
        assert math.isclose(tops,2*n*n/(1000*ns))
        assert math.isclose(n*n/(int(row['visits'])*g),float(row['matrix_guide_MAC_per_visit']))
    for md in (HERE/'README.md',HERE/'geometry/README.md',HERE/'geometry/folded.md'):
        for href in re.findall(r'\]\(([^)\s]+)\)',md.read_text()):
            if href.startswith(('https:','http:','#')):
                continue
            path=(md.parent/href.split('#')[0])
            assert path.exists(),(md,href)
    print(f'{len(rows)} optical replay ledgers and report links checked')


if __name__=='__main__':
    main()
