"""Closed-form minimum contiguous support for every even square-width pair."""
from math import sqrt
import numpy as np
from qnd_forest import stage
from residue_time import data
from bs_modes import record,relative


def check(n):
    h=n//2;A=set(range(-3*h,h));maxcol=0
    for j in range(h):
        possible=set(range(-j-3*h,2*h-j+1))-A
        residues={v%(2*h) for v in possible};assert len(possible)==len(residues)
        for v in residues:
            mirror=(-2*j-v)%(2*h);assert mirror==v or mirror not in residues
        maxcol=max(maxcol,len(possible))
    return maxcol


def test(n,K,pad,case):
    w,v,x=data(n,n,1,case);x=x.real;args=(K,.179,16.,'far',True,'walsh','scalar',17,.2+.3/sqrt(K),'palindrome',pad)
    y,r=stage(w,x,*args);z,s=stage(v,y,*args);truth=x@w.T@v.T;f=1000/(2*n*n)
    return dict(n=n,K=K,padding=pad,case=case,ordinary=relative(z[:-1],truth[:-1]),bounded_stress=relative(z[-1],truth[-1]),
        address_count_both_shaped_bands=r['shaped_source_addresses'],source_if_two_distinct_support_carriers=r['shaped_source_addresses']+2,
        rawspan=r['first_raw_span_thz'],cold_every_visit_fj_mac=(r['all_fresh_each_visit_pj']+s['all_fresh_each_visit_pj'])*f,
        held17_matched_partial_fj_mac=(r['total_cost_pj']+s['total_cost_pj'])*f,all_basis_error=max(r['basis_error'],s['basis_error']),first=r,second=s)


def main():
    rows=[]
    for n,K in ((16,2),(32,4),(48,4),(62,8),(64,8)):
        for ca in ('dense','ones'):
            for p in (0,2,n//8,n//4,None):rows.append(test(n,K,p,ca))
    checked=[dict(n=n,max_omitted_incident_per_group=check(n)) for n in range(2,514,2)]
    record(53,parent=[43,52],name='Dimension-optimal contiguous two-column mirror weights for every even square width and loaded source-energy Pareto sweep',
      construction='For n=m=2h, pair columns j,j+h (0≤j<h). Keep exactly 2n contiguous shaped coefficients per physical band, d=−3h,…,h−1. The pair reflections generate translations by 2h, and d↦−2j−d modulo 2h. Its original weight vertices lie in [−j−3h,2h−j]. The omitted low and high vertices reduce exactly to the residue semicircle [h−j,2h−j] mod 2h, with one representative of each included residue. Reflection about −j sends the interior of that semicircle into the complement; its two endpoints are fixed individually. Thus no connected path has two omitted vertices. Each omitted vertex can anchor the path at zero, retaining every independently prescribed edge sum as in 043. Each pair has 2n independent real desired entries and these effective coefficients are real, hence the 2n per-band contiguous count attains the per-pair dimension bound for this construction. The dual optical bands use 4n shaped tones total with 3nΔ first-order read span. Any wider padding of the interval preserves exactness.',
      hypothesis='Control-frequency ceilings can be met without changing the matrix size through a universal contiguous representation rather than tiling. Widening the proven minimal interval permits some previously pinned solution roots to return to their minimum-energy choices, producing a measurable bandwidth/drive-power tradeoff.',
      falsifier='Check residue proof on every even width through 512, recompile all entries for widths 16,32,48,62,64, and propagate actual two-stage four-field finite-load responses into independent signed matrices including a bounded all-ones stress. Compare minimal, progressively padded and full support at identical K, active gain and optical brightness. N62 has room for two additional fixed support frequencies under 256; N64 has exactly 256 shaped tones before such controls. Extra pump frequencies, reference, physical gain and return infrastructure are not silently rolled into the combinatorial bound.',
      constraints='The minimum is proved for real effective coefficients in this fixed dual-paired representation. No claim about global optimum over arbitrary optical circuits. Finite-load and cost results retain all earlier caveats about dual QPM, pump generation, coherent buffering, native translator, and amplifier or quantum noise. Added fixed support controls assumed distinct for the conservative complete source tally. The raised pump energy needed for narrowed support may offset its smaller raw bandwidth.',even_width_checks=checked,tested=rows)
if __name__=='__main__':main()
