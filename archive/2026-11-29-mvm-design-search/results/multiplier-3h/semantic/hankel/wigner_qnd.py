"""Stochastic loaded pump and quantum-limited gain in a real four-column resident native FWM QND chain."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from resident_qnd import stage
from coherent_return import physical_program
from folded_qnd import grid
from subvisits import HNU_DATA

def main():
    rows=[];R=.99*10**(-.8/10)
    for n,pitch in ((32,25.),(64,25.),(96,17.)):
        ws=dense(n,261126);rg=np.random.default_rng(312656+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(8,n));f=.08;r=.35;m=1<<(n-1).bit_length();pg=[physical_program(w,pitch,f,r,12301+n+j) for j,w in enumerate(ws)]
        for K in (4,8):
            target=X[:K]@ws[0].T@ws[1].T;c=1+(K-1)*(1-R);opt=r*np.sqrt((1+(m*K-1)*(1-R))/((1+(m-1)*(1-R))*c));shots=7
            yy=[];led=[];power=np.mean(target**2)
            for shot in range(-1,shots):
                noisy=shot>=0;xx=X[:K].astype(complex)
                if noisy:xx+=(rg.normal(size=xx.shape)+1j*rg.normal(size=xx.shape))/(2*np.sqrt(60000))
                y,a=stage(pg[0],xx,pitch,f,opt,'power',2,.05,0.,71346+n+shot,.32,'matched','matched',noisy)
                z,b=stage(pg[1],y,pitch,f,opt,'power',2,.05,0.,91346+n+shot,.32,'matched','matched',noisy)
                if shot<0:base=relative(z,target);fresh=(a['total_fj_mac']+b['total_fj_mac'])/2
                else:yy.append(z);led.append((a['total_fj_mac']+b['total_fj_mac'])/2)
            A=np.array(yy);avg=A.mean(0);e=np.mean(abs(A-target)**2,axis=(1,2))/power
            rows.append(dict(width=n,grid=grid(n,pitch),columns_per_reused_pump=K,independent_vacuum_draws=shots,program_return='coherently seeded at t=√R',mean_fj_mac=fresh,
                mean_stochastic_ledger_fj_mac=np.mean(led),noiseless_transfer=base,mean_field_transfer=relative(avg,target),
                monte_carlo_noise=np.sqrt(np.mean(abs(A-avg)**2)/power),monte_carlo_total_rms=np.sqrt(np.mean(e)),
                standard_error_of_rms=np.std(e,ddof=1)/np.sqrt(shots)/(2*np.sqrt(np.mean(e))),maximum_column_rms=np.sqrt(np.max(np.mean(abs(A-target)**2,axis=(0,2))/np.mean(target*target,axis=1)))))
            print(n,K,rows[-1]['monte_carlo_total_rms'],flush=True);save(rows,False)
    save(rows,True)
def save(rows,done):
    doc=dict(sequence=72,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='047/064/066/071',
      name='Stochastic loaded six-field QND, including retained weight phase noise over real independent columns and both physical MVM stages',
      construction='Carry two independent arbitrary programmed native W over four or eight distinct columns each. The returned P pulse and both fixed reference tones use the physically specified passive coherent-injection coupler of 071. Inject native coherent-state input noise once, independent splitter/dimmer and accumulator vacuum, fresh coherent program and reference noise, vacuum at the unused coupler ports and actual optical round-trip loss. After each .5dB computational path, .05dB queue and .03dB section interface, add physical loss and ideal phase-insensitive gain noise. The stochastic bright signal, q/v/b/P/R/S and their generated sidebands propagate under the nonlinear time-domain equations. The amplified stochastic native stages connect without resetting the signal.',
      hypothesis='A small-signal ASE covariance may miss coherent pump noise recirculation, data-induced nonlinear noise and correlations in a managed optical cascade. Near-10% candidate rankings need an end-to-end stochastic test.',
      falsifier='Use a fresh independently compiled mask set, two complete W and 7 independent vacuum ensembles per fixed batch, comparing ordinary field error, Monte Carlo mean bias, noise, pooled complex RMS, individual-column worst RMS and sampling standard error. Full broad envelope nonlinear dynamics, nominal Kerr and 1% tensor mismatch maintained. Report cold group energy including real weight and reference injection.',
      assumptions='Bright-field truncated Wigner treatment adds vacuum to initially unpopulated spectral modes and evolves the classical nonlinear equations; finite-window ordering corrections and exact nonlinear quantum dynamics are not solved. Seven draws yield a first-order statistical uncertainty only. The mandatory extra parametric quartet and additional spatial modes are not turned on in this particular stochastic test; separate 067/069 isolate them. Actual media, optical gain, circuit/DC loss and source efficiency remain conditional.',rows=rows)
    o=OUT/'proposal-072.tmp';o.write_text(json.dumps(doc,indent=2)+'\n');o.replace(OUT/'proposal-072.json')
if __name__=='__main__':main()
