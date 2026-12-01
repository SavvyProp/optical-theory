"""Geometric maximum of one square native map inside 50 and 100 mm² site estimates."""
import json
from sweep import HERE, RANKS, source_pitch, frames, row, validated


def main():
    result={}
    for budget in (50,100):
        best=None
        # With the h² active sites alone costing 1.25 mm² per guide, h>=9 has no way to fit 100.
        for h in range(1,9):
            for lanes in RANKS:
                if 1.25*h*h*lanes>=budget:
                    continue
                for F in range(256,5,-2):
                    if F%lanes:
                        continue
                    n=h*(F-4)
                    if best and n<best['n']:
                        break
                    for p in source_pitch(F):
                        for frame in frames(F,lanes,p):
                            r=row(n,h,lanes,F,p,4,frame)
                            if r and r['area']<=budget and (best is None or (n,r['tops'])>(best['n'],best['tops'])):
                                best=r
        result[budget]=validated(best)
        print(budget,best['n'],best['rails'],best['lanes'],best['teeth'],round(best['area'],2),round(best['tops'],2),flush=True)
    (HERE/'native-capacity-at-area.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
