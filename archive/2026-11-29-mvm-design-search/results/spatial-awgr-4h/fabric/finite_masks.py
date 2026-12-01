"""Matrix-free, all-basis fit of time-gated MVM pump masks on a bounded comb.

The shared mux, analog SOA bandpass and local demux are real finite optical
operators and are differentiated by their physical linear adjoints. The target
is the complete two-dimensional external field at every time sample. The solve
uses exactly the permitted pump bins and any deliberately added guard bins.
"""
import numpy as np
from circular_port import flow as circulate


class FiniteProgram:
    def __init__(self,tile,frequencies,*,batch=16):
        self.tile=tile;self.u=frequencies;self.m=tile.m;self.n=tile.n;self.fs=tile.fs;self.batch=batch
        c=tile.c;self.args=dict(pitch=c['pitch'],edge_ps=c['commutator_edge_ps'],switch_db=c['switch_db'])
        self.fun=tile.raw_cal
        if c.get('chart')!='interleaved' or c['bus_wrapper']!='active' or c['native']!='local':
            raise ValueError('Use a fixed local interleaved chart and a full finite active terminal.')
        raw=tile.encode(np.eye(tile.n));self.global_car=tile.car
        previous=tile.actual
        try:
            tile.actual=self.fun
            self.incident=tile.input(raw)/(tile.port*tile.norm*tile.txlevel)
        finally:tile.actual=previous
        self.reorder=(-np.arange(self.m))%self.m
        self.ext=4*self.fs;self.sl=slice(self.fs,2*self.fs)
        self.analog=tile.bush(np.fft.fftfreq(self.ext)*self.fs)
        t=(np.arange(self.fs)+.5)/self.fs;edge=c['output_shutter_edge_ps']*c['pitch']/1000
        self.window=np.sin(np.pi/2*np.minimum(1.,np.minimum(t,1-t)/edge)) if edge else 1.

    def analog_apply(self,bus,adjoint):
        buf=np.zeros((len(bus),self.ext),complex);buf[:,self.sl]=bus
        h=self.analog.conj() if adjoint else self.analog
        return np.fft.ifft(np.fft.fft(buf,axis=-1)*h,axis=-1)[:,self.sl]

    def terminal(self,raw,adjoint=False):
        """Forward input is a global-frame field at each stationary guide q."""
        if not adjoint:
            x=np.empty_like(raw);x[:,self.reorder]=raw
            bus=circulate(x,self.fun.mux,**self.args)[:,0];bus=self.analog_apply(bus,False)
            x=np.zeros_like(raw);x[:,0]=bus
            return circulate(x,self.fun.demux,**self.args)*self.global_car.conj()*self.window
        x=raw*self.global_car*self.window;bus=circulate(x,self.fun.demux,adjoint=True,**self.args)[:,0]
        bus=self.analog_apply(bus,True);x=np.zeros_like(raw);x[:,0]=bus
        return circulate(x,self.fun.mux,adjoint=True,**self.args)[:,self.reorder]

    def forward(self,h):
        m,fs,n=self.m,self.fs,self.n
        coeff=np.zeros((m,m,fs),complex);coeff[:,:,(self.u%fs)]=h.transpose(1,2,0)
        pump=np.fft.ifft(coeff,axis=2)*fs
        out=np.empty((n,m,fs),complex)
        for j in range(0,n,self.batch):
            sl=slice(j,j+self.batch)
            x=np.einsum('bct,qct->bqt',self.incident[sl].conj(),pump,optimize=True)
            out[sl]=self.terminal(x)
        return out

    def backward(self,res):
        acc=np.zeros((self.m,self.m,self.fs),complex)
        for j in range(0,self.n,self.batch):
            sl=slice(j,j+self.batch);z=self.terminal(res[sl],True)
            acc+=np.einsum('bct,bqt->qct',self.incident[sl],z,optimize=True)
        return (np.fft.fft(acc,axis=2)[:,:,self.u%self.fs]/self.fs).transpose(2,0,1)

    def gram_check(self):
        rng=np.random.default_rng(707);n,m,fs=self.n,self.m,self.fs
        x=rng.normal(size=(len(self.u),m,m))+1j*rng.normal(size=(len(self.u),m,m))
        z=rng.normal(size=(n,m,fs))+1j*rng.normal(size=(n,m,fs))
        lhs=np.vdot(z,self.forward(x))/fs;rhs=np.vdot(self.backward(z),x)
        return float(abs(lhs-rhs)/max(1e-20,abs(lhs)))


def refine(tile,w,u,h,guard,steps,ridge):
    broad=np.arange(u[0]-guard,u[-1]+guard+1);m=tile.m
    if len(broad)>tile.fs:raise ValueError('Pump-grid alias in finite-mask fit.')
    initial=np.zeros((len(broad),m,m),complex);initial[u-broad[0]]=h
    field=FiniteProgram(tile,broad,batch=tile.c.get('basis_batch',12))
    target=tile.encode(w.T);targetp=np.linalg.norm(target)**2/tile.fs
    current=initial.copy();r=target-field.forward(current);g=field.backward(r)-ridge*(current-initial)
    d=g.copy();gg=float(np.vdot(g,g).real);history=[]
    for k in range(steps+1):
        history.append(dict(step=k,full_basis_rms=float(np.linalg.norm(r)/np.sqrt(targetp*tile.fs)),
                            mask_norm=float(np.linalg.norm(current)**2/np.linalg.norm(initial)**2)))
        if k==steps or gg<1e-20:break
        fd=field.forward(d);den=np.vdot(fd,fd).real/tile.fs+ridge*np.vdot(d,d).real
        alpha=gg/den;current+=alpha*d;r-=alpha*fd
        gn=field.backward(r)-ridge*(current-initial);nextnorm=float(np.vdot(gn,gn).real)
        d=gn+(nextnorm/gg)*d;gg=nextnorm
    return broad,current,dict(history=history,full_basis_training=True,independent_field_checks='loaded seeded native replays',
                              adjoint_relative=field.gram_check() if tile.c.get('test_adjoint',False) else None)
