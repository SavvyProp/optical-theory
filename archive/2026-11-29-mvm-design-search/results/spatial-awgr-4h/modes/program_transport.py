"""Raw external weight-comb waveform and update bandwidth for fixed native modules."""
from dataclasses import replace
import math,json,sys
import numpy as np
from weak import HERE
from ring import Ring,Config,native_weights
sys.path.insert(0,str(HERE))
from quadrature import Front,QuadStage

def waveform(r):
    k=r.k
    Y=np.stack([np.fft.fft(p[...,r.sl],axis=-1)[...,:2*k-1]/r.fs for p in r.mask])
    flat=Y.ravel();over=[];am=np.abs(flat);peak=np.max(am)
    for bits in [4,5,6,7,8,10,12]:
        span=np.maximum(np.abs(Y.real).max(axis=-1,keepdims=True),np.abs(Y.imag).max(axis=-1,keepdims=True))
        # Per-spectrum scale, finite signed Cartesian DAC with nearest rounding.
        delta=np.maximum(span,1e-25)/(2**(bits-1)-1);q=delta*(np.rint(Y.real/delta)+1j*np.rint(Y.imag/delta))
        over.append(dict(bits_per_real_quadrature=bits,relative_RMS_high_field=float(np.linalg.norm(q-Y)/np.linalg.norm(Y))))
    return dict(spectral_coefficients=len(flat),waveform_fraction_within_40dB_amplitude_of_program_peak=float(np.mean(am>=peak*.01)),
                per_spectrum_symmetric_cartesian_quantization=over)

def main():
    cards=json.loads((HERE/'frozen-candidates.json').read_text())['candidates'];out=[]
    for row in cards:
        c=Config(**row['config']);q=bool(row['front']);m,k,p=c.modes,c.teeth,c.parallel;n=m*k*(2 if q else 1);rg=np.random.default_rng(12731)
        if q:
            f=replace(Front(**row['front']),front_fit='none');stage=QuadStage(c,f,5521);stage.program(native_weights(rg,n,'dense'));banks=[stage.A,stage.B]
        else:
            a=Ring(c,5521);a.program(native_weights(rg,n,'dense'));banks=[a]
        v=m*k//p;spectra=len(banks)*m*p*v;coeff=spectra*(2*k-1);rate=1/banks[0].issue_ns
        out.append(dict(id=row['id'],seed=12731,n=n,weight_spectra_per_program=spectra,complex_source_coefficients_per_program=coeff,
                real_independent_W_entries=n*n,simultaneous_matrix_guide_inputs=len(banks)*m*p,number_temporal_packets_per_matrix_guide=v,
                high_teeth_per_packet=2*k-1,rate_Gvec_s=rate,native_refresh_workload=[
                    dict(vectors_per_matrix=R,raw_8bit_W_Tbit_s=8*n*n*rate/1000/R,compiled_8plus8bit_source_Tbit_s=16*coeff*rate/1000/R)
                    for R in (1,96,256,1024)],high_field_banks=[waveform(r) for r in banks],
                limitation='Programmed source field only; DAC, complex-mask synthesis and transmission energy are outside the supplied-comb model. Rounding RMS here precedes optical propagation.'))
    (HERE/'external-program-traffic.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
