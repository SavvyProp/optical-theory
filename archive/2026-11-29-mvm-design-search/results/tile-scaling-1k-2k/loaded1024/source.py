"""Quantize the actual occupied pump teeth; use one calibrated I/Q range per guide."""
import numpy as np
from stationary_edge import RestoredBank


def quantized_engine(bits):
    if bits<2:
        raise ValueError('Signed I/Q quantization requires at least two bits.')

    class QuantizedBank(RestoredBank):
        def __init__(self,c,W,device,**kwargs):
            super().__init__(c,W,device,**kwargs)
            indices=self.pump_u%self.FS
            peak=np.zeros(self.sites)
            for pump in self.pumps:
                spec=np.fft.fft(pump[:,self.sl],axis=-1)[:,indices]/self.FS
                peak=np.maximum(peak,np.max(np.maximum(abs(spec.real),abs(spec.imag)),axis=1))
            step=np.maximum(1e-24,peak/(2**(bits-1)-1))[:,None]
            for pump in self.pumps:
                spec=np.fft.fft(pump[:,self.sl],axis=-1)[:,indices]/self.FS
                data=step*(np.rint(spec.real/step)+1j*np.rint(spec.imag/step))
                field=np.zeros((self.sites,self.FS),complex)
                field[:,indices]=data
                pump[:,self.sl]=np.fft.ifft(field,axis=-1)*self.FS
    return QuantizedBank
