"""Test the actual finite temporal handoff of a delay-coded full-Hankel QND, including off-grid waveforms."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from folded_qnd import grid

def envelopes(w,mode,L,center,guard,corr):
    n=len(w);i,j=np.indices(w.shape);tab=np.zeros((2*n-1,n),complex);tab[i+j,j]=w
    r=np.arange(n) if mode=='fourier' else np.arange(n//2)+.5;d=np.exp(2j*np.pi*r[:,None]*np.arange(n)/n);h=d.conj()@tab.T*(1/n if mode=='fourier' else 2/n)
    # Rectangular integer-period native teeth form an exactly orthogonal
    # optical basis, also for a finite packet. Midpoint samples resolve edges.
    per=8*n+1;t=(np.arange(L*per)+.5)/per;N=len(t);carrier=np.exp(2j*np.pi*t[:,None]*np.arange(n));pumpcarrier=np.exp(2j*np.pi*t[:,None]*np.arange(2*n-1))
    source=h@pumpcarrier.T;tau=r/n-(.5*(min(r)+max(r))/n if center else 0.);s=(t[None,:]-tau[:,None]>=-guard)&(t[None,:]-tau[:,None]<L+guard)
    overlap=s.mean(1)
    if corr=='scalar':s=s/overlap[:,None]
    if corr=='none':s=s.astype(float)
    Y=((source*s).T@d)*carrier.conj()
    if mode=='half':
        # A mode sorter accessing the complete finite spectrum must restore
        # phases as well as tooth order. Ideal continuous per-frequency
        # conjugation maps finite y(t) -> y*(L−t), since L is integral.
        Y=.5*(Y+Y[::-1].conj())
    B=carrier.conj().T@Y/N;T=carrier@w
    res=Y-carrier@B
    return B,dict(waveform_rms=relative(Y,T),native_basis_rms=relative(B,w),outside_native_temporal_power=np.linalg.norm(res)**2/np.linalg.norm(Y)**2,
             retained_projected_fraction=np.linalg.norm(carrier@B)**2/np.linalg.norm(Y)**2,
             maximum_delay_in_periods=max(abs(tau)),minimum_main_overlap=min(overlap),program_power_boost=float(np.sum(abs(h)**2*np.mean(s*s,axis=1)[:,None])/np.sum(abs(h)**2)),
             guard_duplication_power_ratio=2*guard/L)

def main():
    rows=[]
    for n,pitch in ((16,25.),(32,25.),(48,25.),(64,25.),(96,16.),(128,12.5),(256,6.25)):
        ws=dense(n,261126)
        for enc in ('fourier','half'):
          for length,center,guard,corr in [(1,False,0.,'none'),(1,True,0.,'none'),(1,True,0.,'scalar'),(2,True,0.,'none'),(4,True,0.,'none'),
              (2,True,.125,'none'),(1,True,.25,'none'),(1,True,.5,'none')]:
            A,a=envelopes(ws[0],enc,length,center,guard,corr);B,b=envelopes(ws[1],enc,length,center,guard,corr);tar=ws[1]@ws[0]
            err=relative(B@A,tar);rows.append(dict(width=n,source=grid(n,pitch),encoding=enc,integer_periods=length,center_delay=center,cyclic_guard_periods=guard,
               correction=corr,field_width_ps=(length+2*guard)*1000/pitch,nominal_packet_period_ps=1000/pitch,
               whole_native_two_stage_error_if_matched_filter=err,stages=[a,b],max_resolved_non_native_waveform_rms=max(a['waveform_rms'],b['waveform_rms']),
               optical_duty_model='source fixed-slot energy requests scale with pulse length for the same effective four-wave angle; stated separately from guard copying'))
        print(n,flush=True)
    doc=dict(sequence=70,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='055/068',
       name='Finite optical pulse and cross-frequency spill from the fixed Fourier delay; center the delay and re-create a cyclic guard at each handoff',
       construction='Use normalized finite rectangular optical packets lasting an integer L comb periods. Each native tooth is one orthogonal temporal mode; explicitly synthesize EVERY physical raw idler product at 8N+1 time samples per period for EVERY basis input. The data arm’s relative group delay shifts its actual rectangular envelope before the programmable comb mixes it against the stationary accumulator. Center the total delay excursion about zero by a known uniform initial offset; its additional deterministic spectral phase can be reassigned to source/output via exp(iαj)=exp(iα(i+j))exp(−iαi). Compare scalar per-mask overlap precompensation, longer packets and cyclicly extended input edges. The half compiler uses an explicitly ideal full-spectrum quadrature projector. Quantify energy outside the native finite-pulse subspace as well as projected Wx.',
       hypothesis='Point-like comb teeth miss temporal truncation from repeated fixed delays. Extending only the first and last part of the periodic data-comb envelope can restore exact overlap while leaving the targeted emitted central packet unchanged. A real cascade has to regenerate these guards and price the time/fill needed for both input and output.',
       falsifier='Two independently supplied dense W at widths 16–256. Compare complete output waveform against the native rectangular basis transfer and separate matched-projection from lost temporal-mode energy. Compute two-stage matrix error with an explicit ideal native matched filter, so discarded non-native energy is visible. Track source energy boost, maximum physical data displacement, native packet duration and extra guard energy for both N-slot and N/2-slot schedules.',
       assumptions='Envelope-only exact QND arithmetic, with equally spaced coherent non-dispersive lines, sharp rectangular pulse edges and ideal spectral reversal/projection. Actual dispersion, nonlinear source loading, gain, full Kerr and nonideal matched filtering are separate tests in 059–069. A cyclic guard requires native end-to-end regenerated optical repetitions or an actively restored delay copier; 2g/L is the extra optical data per packet at fixed intensity. Extending L increases FWM pulse energy roughly L at fixed nonlinear interaction and reduces throughput; no inexpensive guard is presumed. The compound baseband cannot be treated as a signed native output merely because its matched-filter coefficients look correct.',rows=rows)
    (OUT/'proposal-070.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':main()
