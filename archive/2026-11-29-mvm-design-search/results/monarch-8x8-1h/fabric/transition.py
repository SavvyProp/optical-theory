"""Full-waveform first-Born CRT tile bank with independently timed optical wrappers.

Only the input duplicate splicer and output tail splitter are nonideal here.
Settings are clean-isolation lower bounds: ideal switch extinction, instantaneous
load/crop at the ring and shutter, flat group delays, ideal DFT interferometers.
"""

from itertools import product
import numpy as np
from scipy.linalg import hadamard

from crt_fabric import T_PS, chart, router_fir, write


def angle(t, edge_ps, offset_ps):
    # Smooth monotone rotation. Isolated-port power sin²(theta) has the
    # specified 10--90% temporal width.
    u = t-T_PS-offset_ps
    if edge_ps == 0:
        return np.pi/2*(u>=0)
    gamma = np.arctanh(1 - 4*np.arcsin(np.sqrt(.1))/np.pi)
    return np.pi/4*(1+np.tanh(2*gamma*u/edge_ps))


def matrix(kind, seed, n):
    rng = np.random.default_rng(seed)
    if kind == 'gaussian':
        return rng.normal(size=(n,n))/np.sqrt(n)
    if kind == 'hadamard':
        return hadamard(n)/np.sqrt(n)
    if kind == 'permutation':
        return np.eye(n)[rng.permutation(n)]
    if kind == 'aligned':
        return np.ones((n,n))/np.sqrt(n)
    raise ValueError(kind)


class Transfer:
    def __init__(self, native, kind, seed, samples=8*9*12):
        self.samples=samples
        self.t=T_PS*np.arange(samples)/samples
        f=np.array(chart(native)['frequencies'])
        self.modes=f
        self.tones=np.exp(2j*np.pi*f[:,None]*self.t/T_PS)
        self.w=matrix(kind,seed,len(f))
        self.pump=np.zeros((9,8,samples),complex)
        for r,p in product(range(9),range(8)):
            a=np.where(f%9==r)[0]; b=np.where(f%8==p)[0]
            coeff=np.zeros(2*int(f[-1])+1)
            addr=f[a,None]+f[b]
            assert len(np.unique(addr))==addr.size
            coeff[addr]=self.w[np.ix_(a,b)]
            self.pump[r,p]=np.fft.ifft(coeff,n=samples)*samples

    def one(self, x, ein, eout, ibias, obias, passive_in=False, passive_out=False,
            edge_phase_rad=0., crop_fraction=1.):
        t=self.t; samples=self.samples; native=x@self.tones
        if passive_in:
            dup=np.tile(native/2,2)
            in_gain=.5
        else:
            first=np.cos(angle(t,ein,ibias))
            second=np.sin(angle(t+T_PS,ein,ibias))
            dup=np.r_[native*first,native*second*np.exp(1j*edge_phase_rad)]/np.sqrt(2)
            in_gain=1/np.sqrt(2)
        routed=router_fir(dup, 8, samples)
        # Any T-wide crop on the fully duplicated plateau is exact with an
        # instantaneous splice. We compensate its known frequency phase.
        start=round(crop_fraction*samples)
        keep=routed[:,start:start+samples]
        begin=start%samples
        pump=np.roll(self.pump,-begin,axis=-1)
        idler=np.sum(pump*np.conj(keep)[None,:,:],axis=1)
        common=router_fir(idler,9,samples,inverse=True)
        early=common[:samples]; late=np.pad(common[samples:],(0,samples-len(common[samples:])))
        if passive_out:
            folded=(early+late)/2
            out_gain=.5
        else:
            folded=(np.cos(angle(t,eout,obias))*early
                    + np.sin(angle(t+T_PS,eout,obias))*late)/np.sqrt(2)
            out_gain=1/np.sqrt(2)
        # Restore reference time by undoing the selected crop after native
        # carrier synthesis. This metric covers the selected output window.
        folded=np.roll(folded,begin)
        true=(self.w@x)@self.tones
        z=folded/(in_gain*out_gain)
        return np.linalg.norm(z-true)**2, np.linalg.norm(true)**2, np.vdot(true,z), np.linalg.norm(z)**2


def evaluate(model, vectors, inputs, outputs, offset_i=0, offset_o=0, phase=0, crop_fraction=1.,
             passive_in=False, passive_out=False):
    terms=[model.one(x,inputs,outputs,offset_i,offset_o,passive_in,passive_out,phase,crop_fraction)
           for x in vectors]
    error,energy,corr,actual=np.sum(terms,axis=0)
    ratio=corr/energy
    # Gain-fit error is projective on the entire panel, not refit per sample.
    fitted=np.sqrt(max(0.,np.real(actual/energy/abs(ratio)**2-1)))
    return dict(full_packet_rms=float(np.sqrt(np.real(error/energy))), gain_fitted_rms=float(fitted),
                common_signed_field_gain_db=float(20*np.log10(abs(ratio))),
                normalized_worst_vector_rms=float(max(np.sqrt(v[0]/v[1]) for v in terms if v[1]>1e-15)),
                interface_wrap_db=3.010299956639812*(2+passive_in+passive_out))


def main():
    rows=[]
    rng=np.random.default_rng(54172)
    cases={'white':rng.normal(size=(4,64)),
           'aligned':[np.ones(64)], 'basis':np.eye(64)[::8]}
    edges=(0,.5,1,2,4,8,16,33,80,160)
    for native,kind in product(('dense','punctured'),('gaussian','hadamard','permutation','aligned')):
        model=Transfer(native,kind,9923)
        for case,xs in cases.items():
            for edge in edges:
                for pi,po in ((False,False),(False,True),(True,False),(True,True)):
                    if pi and po and edge:continue
                    result=evaluate(model,xs,edge,edge,passive_in=pi,passive_out=po)
                    rows.append(dict(native=native,matrix=kind,vectors=case,
                                transition_10_90_ps=edge,passive_input=pi,passive_output=po,
                                **result))
    write('switch-edges.csv',rows)


if __name__=='__main__':main()
