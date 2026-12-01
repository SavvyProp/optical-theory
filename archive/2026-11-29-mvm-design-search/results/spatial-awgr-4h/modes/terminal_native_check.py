"""Weak full-packet aperture/drive tradeoff, summed over all native matrix coefficients."""
import json
import numpy as np
from ring import terminal_inverse,rotation
from weak import HERE

def trial(k,edge,margin,spill,reg=.10,source_comp=True):
    fs=6*k;t=np.arange(3*fs)/fs-1;mid=(k-1)/2;f=np.fft.fftfreq(3*fs,1/fs);bins=np.arange(1-k,2*k-1)
    h=np.sin(np.pi/2*np.clip((mid+3.+2.-abs(f-mid))/2.,0,1))
    raw=np.zeros((3*fs,len(bins)),complex);raw[fs:2*fs]=np.exp(2j*np.pi*np.outer(t[fs:2*fs],bins))
    A=np.fft.ifft(np.fft.fft(raw,axis=0)*h[:,None],axis=0)
    window=None
    if edge:
        w=np.sin(rotation(t+margin/40,edge/40))*np.cos(rotation(t-1-margin/40,edge/40))
        A*=10**(-.15/20)*(w+1j*10**(-30/20)*np.sqrt(np.maximum(0.,1-w*w)))[:,None]
        if source_comp:window=(edge/40,margin/40,.15,30.)
    T=raw[:,k-1:2*k-1];M=terminal_inverse(k,fs,3.,2.,reg,spill,None,window)
    se=tail=drive=0.
    for j,W in enumerate(M):
        s=slice(k-1-j,k-1-j+2*k-1);Y=A[:,s]@W
        se+=np.sum(abs(Y[fs:2*fs]-T[fs:2*fs])**2)/fs
        tail+=(np.sum(abs(Y[:fs])**2)+np.sum(abs(Y[2*fs:])**2))/fs
        drive+=np.sum(abs(W)**2)
    return dict(k=k,after_filter_gate_ps=edge,gate_margin_ps=margin,spill_weight=spill,source_knows_gate=source_comp,
          in_T_linear_full_basis_rms=float(np.sqrt(se)/k),outside_T_linear_power_over_target=float(tail/k**2),
          whole_3T_linear_full_basis_rms=float(np.sqrt(se+tail)/k),programmed_power_relative_to_ideal_Fourier=float(drive/k**2))

def main():
    rows=[trial(32,*c) for c in [(0,0,.1),(0,0,1.),(0,0,4.),(4.,.7,.1),(4.,.7,.4),(4.,.7,1.),(10.,3.,.4),(10.,5.,.4),(33.,12.,.4),(33.,16.5,.4)]]
    rows += [trial(64,*c) for c in [(0,0,.10),(0,0,1.),(4.,.7,.4),(10.,5.,.4)]]
    (HERE/'terminal-native-basis.json').write_text(json.dumps(rows,indent=1)+'\n')
    print([(x['k'],x['after_filter_gate_ps'],x['spill_weight'],round(x['whole_3T_linear_full_basis_rms'],4)) for x in rows])
if __name__=='__main__':main()
