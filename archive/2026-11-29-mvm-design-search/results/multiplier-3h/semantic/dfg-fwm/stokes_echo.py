"""Echo the diagonal Kerr while retaining the desired compound exchange."""
import numpy as np
from bs_modes import record,relative
from residue_time import data
from stokes_qnd import stage


def calc(n,K,g,G,ep,case,sup,echo,physical,steps=3):
    w,v,x=data(n,n,1,case);x=x.real[[0,1,5]];args=(K,g,G,ep,17,sup,steps,False,echo)
    y,r=stage(w,x,*args);z,s=stage(v,y,*args);truth=x@w.T@v.T;f=1000/(2*n*n)
    return dict(n=n,K=K,g=g,G=G,epi=ep,case=case,diagonal_strength=sup,echo=echo,steps=steps,physical_model=physical,ordinary=relative(z[:-1],truth[:-1]),
        bounded=relative(z[-1],truth[-1]),worst_data_recovery=max(r['retained_native_error'],s['retained_native_error']),
        scheduled_partial_fj_mac=(r['held_sum_elec_pj']+s['held_sum_elec_pj'])*f,fresh_partial_fj_mac=(r['fresh_each_visit_elec_pj']+s['fresh_each_visit_elec_pj'])*f,
        independent_nonlinear_sections_in_one_program=1 if echo is None else 2*echo[0]+1,relative_weight_port_pi_flips=0 if echo is None else 2*echo[0],
        first=r,second=s)


def main():
    rows=[]
    for n,K in ((8,2),(16,4),(32,4)):
        for case in ('dense','ones'):
            for s,ec in ((0.,None),(1.,None),(.1,(1,0.,0.)),(1.,(1,0.,0.)),(1.,(2,0.,0.)),(1.,(4,0.,0.)),
                 (1.,(4,.001,.015)),(1.,(4,.01,.015)),(.1,(2,.001,.015))):
                rows.append(calc(n,K,.179,16.,1.,case,s,ec,'averaged_signed_Kerr_domain'))
    record(50,parent=49,name='Sign-alternating nonlinear domain echo for unwanted SPM/XPM in the native compound-FWM Stokes multiplier',
      construction='A π rotation on one shaped port flips the desired exchange operator X_AQ X_BP while leaving ordinary diagonal Kerr invariant. In a second section flip the material nonlinearity AND that port phase, so the physical generator becomes +H_exchange−H_diag. A symmetric composite domain uses (H_ex+H_diag)/4, (H_ex−H_diag)/2, (H_ex+H_diag)/4, repeated M times at total fixed interaction. Explicitly propagate the full optical states in this toggling frame. Remaining errors are from noncommutation of diagonal and exchange terms, unequal signed responses and interfacial loss. Each block needs 2M abrupt physical sign boundaries or an equivalent phase-conjugating return. Count added interface loss and 2M phase-flip elements.',
      hypothesis='The severe 049 diagonal phase problem can be reduced only if diagonal and useful exchange can be controlled independently. Time-symmetric average-Hamiltonian cancellation suppresses the diagonal term to first order without weakening the desired integrated exchange. Effective Kerr phases adjustable in sign were demonstrated through cascaded quadratic nonlinearities, but producing the same matched four-spatial-mode tensor with reversed sign across the full multi-THz band is a distinct requirement.',
      falsifier='Compare full copolarized diagonal interaction, 0.1×, then 1/2/4 echo repeats with exactly matched negative amplitude or 0.1%/1% imbalance and .015dB per interface. Preserve native external signed complex field between independent W1/W2. Check actual retained input, bound-preserving all-ones stress, and incremental physical parts. Small fitted error in this hypothetical device is not evidence an ordinary one-polarization FWM chip implements its required Hamiltonian.',
      constraints='Sublayers preserve full original integrated length and use the favorable .3dB guide assumption; interface loss is added to data, accumulator and pump-return ledgers. Source insertion and group velocity mismatch through each domain and measured material suitability remain open. A phase-conjugating alternative would require two powered conjugators per return and introduce quantum noise; it is not credited with zero energy. Quantum fluctuations of the mono beam and residual unmodeled FWM channels are additional limits.',sources=['https://opg.optica.org/ol/abstract.cfm?uri=ol-19-23-1949','https://opg.optica.org/ol/abstract.cfm?uri=ol-39-5-1105'],tested=rows)
if __name__=='__main__':main()
