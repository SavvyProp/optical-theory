"""Reverse nonlinear material sign and flip only the weight comb phase to retain desired terms without optical conjugators."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from folded_qnd import covariance,grid
from kerr_qnd import execute
from statistical_qnd import fit

def main():
    rows=[]
    for n,pitch in ((16,25.),(32,25.),(64,25.),(96,16.),(128,12.5)):
        rg=np.random.default_rng(15993+n);x=rg.uniform(-np.sqrt(3),np.sqrt(3),(5,n));ws=dense(n,261126);target=x@ws[0].T@ws[1].T
        for bright,rf in ((.15,.35),(.08,.35),(.12,.15)):
            prog=[fit(w,(pitch,rf,bright,1.,.8),2,8577+n+j)[0] for j,w in enumerate(ws)]
            for sw,delta,loss in [(0,0.,0.),(1,0.,0.),(2,0.,.03),(4,.01,.03),(2,.03,.1),(4,.05,.2)]:
                Y,A=execute(prog[0],x,pitch,bright,rf,1.,'scalar',n//8,4,8,sw,False,0,(delta,loss));Z,B=execute(prog[1],Y,pitch,bright,rf,1.,'scalar',n//8,4,8,sw,False,0,(delta,loss))
                aa,ax,ap=covariance(prog[0],n//8,bright,db=.5+sw*loss);bb,bx,bp=covariance(prog[1],n//8,bright,db=.5+sw*loss);op=bb@aa
                v=op@op.T/(4*60000)+bb@ax@bb.T+bx+bp;sig=np.sqrt(np.trace(v)/(n*np.mean(target*target)))
                er=relative(Z,target);cost=.5*sum(y['scoped_fj_mac']+y['managed_interface_fj_mac'] for y in (A,B))
                rows.append(dict(width=n,grid=grid(n,pitch),internal_power=bright,ref_fraction=rf,nonlinear_sign_switches_per_mask=sw,negative_tensor_mismatch=delta,
                    extra_interface_loss_db=loss,signed_complex_pair=er,unloaded_noise_with_all_interfaces=sig,combined_proxy=np.hypot(er,sig),
                    mean_electrical_fj_mac=cost,stages=[A,B]))
            print(n,bright,flush=True)
        save(rows,False)
    save(rows,True)
def save(rows,done):
    doc=dict(sequence=64,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='041/059/061/062/063',
       name='Alternate opposite χ³ sections and flip only the programmable pump π so desired QND accumulates while unknown Kerr phase cancels',
       construction='Use alternating positive and negative effective cubic media within each mask’s propagation length. Apply a fixed π phase shift ONLY to the spatially separate P program field whenever the material sign changes; restore its physical convention on exit. Both desired couplings contain P to odd degree: Bragg κ_B P R* and pair-creation κ_S P S. Reversing χ³ and P together preserves both desired generators and the intended finite pump dynamics in the toggled program coordinate. Self-phase and cross-phase, depending on intensities rather than programmable phase, change sign. Symmetric +/−/+ or repeated fractional sections cancel them progressively while light remains optical and no phase-conjugating copies are made.',
       hypothesis='The phase-conjugator energy/noise of 062 is avoidable if the cubic medium itself changes sign and a fixed optical sign on P preserves the desired term. This addresses the unknown x-dependent Kerr phase that source-waveform-only compensation could not remove.',
       falsifier='Use full complex six-envelope nonlinear propagation with all reference and program sidebands within each mask, nominal Kerr, finite source depletion and two independently programmed W. Compare 1/2/4 sign switches per mask, symmetric random deviations in the entire negative SPM/XPM tensor and realistic explicit source/signal loss at each sign boundary. Full two-stage field error, unperturbed covariance with paid extra gain, and actual six-field optical intensity at every interface enter the ledger.',
       assumptions='Positive and negative χ³ sections must deliver matched magnitude for TWO specific nondegenerate interactions and opposite material response for all relevant SPM/XPM tensor elements over the full comb. This is a demanding hypothetical materials/QPM constraint, not established by the numerical model. The four-mediator χ² route in 063 is one separately tested implementation family, while absorption and dispersion can differ. Static π shifter must act only on the P spatial mode although R shares its central optical frequency. Each extra interface pays specified insertion/restoration in all six fields at source/gain efficiency, main path .5dB, 60k native photons; intrinsic noise of finite pumps, excess gain noise and additional parasitic χ³ terms remain outside this accounting. Fresh weights and two returned fixed references priced.',rows=rows)
    t=OUT/'proposal-064.tmp';t.write_text(json.dumps(doc,indent=2)+'\n');t.replace(OUT/'proposal-064.json')
if __name__=='__main__':main()
