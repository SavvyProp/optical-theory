"""Precision-constrained output coupling of physical, autonomously reused weights."""
import numpy as np
from qnd_resident import target,stage
from bs_modes import record,relative


def test(n,K,life,sch,theta,code,db):
    w,v,x=target(n,17,life);rng=np.random.default_rng(743)
    if code=='same':g=np.ones(17);h=g
    elif code=='quadratures':g=(1j)**np.arange(17);h=(1j)**(np.arange(17)+1)
    else:g=np.exp(2j*np.pi*rng.random(17));h=np.exp(2j*np.pi*rng.random(17))
    p=(K,.179,16.,life,sch,'fixed',db,True);y,r=stage(w,x*g[:,None],*p,coupler=theta);y/=g[:,None];z,s=stage(v,y*h[:,None],*p,coupler=theta);z/=h[:,None]
    truth=np.array([b@a@xx for a,b,xx in zip(w,v,x)]);er=np.linalg.norm(z-truth,axis=1)/np.linalg.norm(truth,axis=1);f=1000/(2*n*n)
    return dict(n=n,K=K,life=life,schedule=sch,coupler_power=theta,internal_global_phase=code,hold_db_ns=db,maximum_relative=float(max(er)),
       ordinary=relative(z[:-1],truth[:-1]),stress=relative(z[-1],truth[-1]),partial_fj_mac=(r['partial_elec_pj_per_column']+s['partial_elec_pj_per_column'])*f,
       total_source_wall_pj_per_column=(r['weights_startup_pj']+r['weights_topup_pj']+s['weights_startup_pj']+s['weights_topup_pj'])/.25/2,
       first=r,second=s)


def main():
    rows=[]
    for n,K in ((32,2),(64,4)):
        for life in (1,17):
            for sch,db in (('phase',0.),('phase',.2),('single',0.)):
                for theta in (.25,.45,.65,.80,.90,.96,1.):
                    for code in (('same','quadratures','random') if life==17 and db==0 and sch=='phase' else ('same',)):
                        rows.append(test(n,K,life,sch,theta,code,db))
    record(48,parent=41,name='Optimized passive return coupler for precision-constrained finite-interval QND pump reuse with independent matrices and columns',
       construction='Use the same real event schedule and actual surviving optical fields as 041, but choose the feedback coupler power transfer theta independently of ring transmission R. Returned field enters with amplitude sqrt[R(1−theta)], and the fixed coherent injection repaying nominal linear loss costs |1−sqrt[R(1−theta)]|²/theta times nominal mask power. Increasing theta deliberately replaces more of the distorted stored spectrum on every visit. No matched-mode selector, W-dependent measurement, or oracle reinjection. Optionally apply a reversible single global phase to each independent input vector and undo it after the full native module to decorrelate mirror-depletion errors; original public Wx is unchanged in the ideal complex-linear one-sided construction.',
       hypothesis='Critical coupling minimizes injection for an undistorted return, but observed 041 mode errors justify intentionally lowering closed-loop memory. An optimum under a specified end-to-end accuracy can require a substantially open coupler. The energy ratio then approaches the true fresh-W cost and the extra part is one programmable broadband coupler per stored circuit.',
       falsifier='Sweep theta=0.25..1 at fixed physical survival and schedule; trace 17 legal held-out columns over two independent native modules with full loaded pump fields and positive optical gain. Compare both matrix lifetimes, 0 vs 0.2dB/ns additional hold and real in-flight head counts. Theta=1 makes the old optical field irrelevant and must reproduce the fresh elliptical precision result while preserving correct source charge. Optional clocked phase codes are physically unpriced sensitivity tests.',
       constraints='Core only plus input/accumulator and native brightness gain. Source mirror initialization and frequency conversion still require 042, 044 or 047. The coherent drive phase/bias must be stable over the chosen 17-column memory window and optical data stays in native encoding at public boundaries. Amplifier vacuum and bright quantum fluctuations are omitted from deterministic tolerance; 039 gives a separate zero-input noise test. Setting theta=1 removes any need to store old heads in a physical implementation; the underlying scheduler still records them because its function is identical.',tested=rows)
if __name__=='__main__':main()
