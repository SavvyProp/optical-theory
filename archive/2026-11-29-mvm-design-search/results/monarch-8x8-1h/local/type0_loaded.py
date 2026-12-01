"""Two pumped degenerate traveling-wave arms implementing a nondegenerate DFG.

Run 8 visits on each of 8 sites (16 simultaneous physical guides, or 8 guides
with twice the serial visits), exact CRT cyclic filters at the packet boundaries.
Every selected native output and all intervening optical frequencies propagate.
Pump phases and losses are included; the measurement only gives SHG *intensity*.
"""
import argparse,json
import numpy as np
from loaded import HERE,PHOTON,SOA,kernel,norms
from phase_aperture import geometry,piecewise_H
from native_filter import rows
from packet_projection import add_comb

def waveform(a,idx,ns):
    z=np.zeros((*a.shape[:-1],ns),complex);z[...,idx%ns]=a
    return np.fft.ifft(z,axis=-1)*ns

def make_profile(name):
    if name=='flat':return np.ones(1,complex),0.
    if name=='uniform':return np.ones(1,complex),3.75034
    f=json.loads((HERE/'type0-fit.json').read_text())
    k=int(name.split('-')[1]);p=f['profiles'][k]
    h=np.array(p['normalized_profile_re'])+1j*np.array(p['normalized_profile_im'])
    if name.endswith('-rev'): h=h[::-1].conj()
    return h,float(f['central_lobe_equivalent_ps'])

class NativePair:
    def __init__(self,seed=552,kind='dense',profile='fit-0',pitch=25.,db=29.,bright=180000,
        ns=384,mult=1,extra_walk=0.,phase_error=0.,amplitude_error=0.,pump_phase_error=0.,
        return_db=1.08,retained=.8,reads=96,hops=.35,wrap_db=6.0206,port_db=1.,arm_peak=None,program=None,length_mm=21.,
        native_db_cm=0.,high_db_cm=0.,intrinsic_boost=1.,echo_count=0,echo_low_db=0.,echo_high_db=0.,common_mismatch_cycles=0.):
        self.br=bright;self.db=db;self.ns=ns;self.pitch=pitch;self.g=10**(db/10)
        self.half=10**(-wrap_db/40);self.tap=10**(-port_db/40)
        self.slot=self.half*self.tap;self.hop=10**(-hops/20)
        self.return_amp=10**(-return_db/20);self.retained=retained;self.reads=reads
        self.ph=phase_error;self.imbal=amplitude_error;self.pump_err=pump_phase_error
        self.rng=np.random.default_rng(seed);w=rows(kind,self.rng);self.w=w
        if program is not None:w=program
        f,ins,outs=geometry('crt');self.modes=f;self.cols=[np.flatnonzero(ins==j) for j in range(8)]
        self.rows=[np.flatnonzero(outs==j) for j in range(8)]
        self.photon=PHOTON;self.arm_slope=18.5*(length_mm/21.)**2*intrinsic_boost/(1000/pitch) if arm_peak is None else arm_peak
        self.norm=np.sqrt(self.arm_slope*2*PHOTON*bright)
        if profile=='mirror-apodized':
            from reciprocal_qpm import profile as reciprocal_profile
            tau=3.75034*length_mm/21.
            h,_,_,_=reciprocal_profile(pitch,tau+extra_walk)
        elif profile=='qpm12':
            from phase_aperture import chirp_choice,optimize_phase
            tau=3.75034*length_mm/21.
            u=(f[None,:]+f[:,None]-70)*pitch/1000*tau
            c,_=chirp_choice(u,.04)
            phases,_=optimize_phase(u,12,c)
            h=np.exp(1j*phases)
        else:
            h,tau=make_profile(profile);tau*=length_mm/21.
        tau+=extra_walk
        self.nativeatt=10**(-native_db_cm*length_mm/10/20)
        self.highatt=10**(-high_db_cm*length_mm/10/20)
        # Divide material into matched segments or use a fine grid for uniform QPM.
        self.chi=np.repeat(h,max(mult,12 if len(h)==1 else 1))
        M=len(self.chi);self.M=M
        self.common_halfphase=np.exp(1j*np.pi*common_mismatch_cycles/M)
        self.echoes=set(round(m*M/(echo_count+1)) for m in range(1,echo_count+1))
        self.ec_low=10**(-echo_low_db/20)
        self.ec_high=10**(-echo_high_db/20)
        self.nativeend=self.nativeatt*self.ec_low**len(self.echoes)
        echo_number=np.cumsum([j in self.echoes for j in range(M)])
        ft=np.fft.fftfreq(ns,1/ns)*pitch/1000
        # The SHG subplot gives no signed pump group delay. Its magnitude is
        # inferred from the central lobe and treated as positive for this test.
        # GVD is taken from the paper times 2.1 cm (representative values).
        self.dfund=.5*(2*np.pi*ft)**2*.004*(length_mm/21)
        self.dpump=2*np.pi*ft*tau+.5*(2*np.pi*ft)**2*.0063*(length_mm/21)
        self.df=np.exp(-.5j*self.dfund/M)*self.nativeatt**(.5/M);self.dp=np.exp(-.5j*self.dpump/M)*self.highatt**(.5/M)
        self.masks=[]
        midpoint=35
        # deembed deterministic, common group dispersion at guide boundaries.
        # Their phase is carried by the physical pre/post propagation reference;
        # order-dependent residual phase can instead be programmed per mask.
        def di(df,bins):return df[bins%ns]
        self.pre_f=np.exp(.5j*self.dfund);self.pre_p=np.exp(.5j*self.dpump)
        self.max_inv=0.;self.min_abs=1.;self.max_pin=0.;self.mean_inverse=0
        for t in range(8):
            pW=np.zeros((8,ns),complex)
            for s in range(8):
                r=(s-t)%8
                ic=self.cols[s];rr=self.rows[r];x=f[ic]-midpoint;y=f[rr]-midpoint
                q=x[None,:]+y[:,None]
                # Adjust static per-site QPM center on the measured SHG basis.
                # In this implementation sites keep input residue and visit all
                # output residues, so there is one shared carrier. Program uses
                # that physical plane, not an independently adjustable visit.
                m=di(self.dpump,q)-di(self.dfund,x)[None,:]-di(self.dfund,y)[:,None]
                z=(np.arange(M)+.5)/M-.5
                H=np.sinc(m/(2*np.pi*M))*np.mean(np.exp(-1j*m[...,None]*z)*self.chi*self.highatt**(z+.5)*self.ec_high**echo_number,axis=-1)*self.nativeend
                self.min_abs=min(self.min_abs,float(np.min(abs(H))))
                self.max_inv=max(self.max_inv,float(np.max(1/np.maximum(abs(H)**2,1e-25))))
                self.mean_inverse+=float(np.sum(abs(w[np.ix_(rr,ic)])**2/abs(H)**2)/np.sum(abs(w)**2))
                coeff=w[np.ix_(rr,ic)]/(np.sqrt(self.g)*self.slot**2*(self.hop*self.nativeend)**7*H)
                assert len(np.unique(q))==64
                pW[s]=waveform(coeff.ravel(),q.ravel(),ns)
            self.masks.append(pW)
        self.masks=np.asarray(self.masks)
        self.real_r=np.array([np.exp(.5j*self.ph)*(1+self.imbal),np.exp(-.5j*self.ph)*(1-self.imbal)])
        # Absorb common gain of the pair into the nominal convention. Imbalance
        # is a bounded differential mismatch sensitivity, not a power source.
        self.real_r/=max(abs(self.real_r))
    def shift(self,z,filt):return np.fft.ifft(np.fft.fft(z,axis=-1)*filt,axis=-1)
    def arm(self,A,P):
        # Known diagonal dispersion retiming deembedded. The pump profile and
        # idler/input carrier calibration are independent of the data values.
        A=self.shift(A,self.pre_f);P=self.shift(P,self.pre_p)
        M=self.M
        for j,ch in enumerate(self.chi):
            if j in self.echoes:
                # A and P contain both opposite-arm fields on axis zero.
                # At 770 nm this is a cross connection plus a fixed pi phase.
                # At the native wavelength the two lanes continue straight.
                P=-P[::-1]*self.ec_high
                A*=self.ec_low
            A=self.shift(A,self.df);P=self.shift(P,self.dp)
            if self.common_halfphase!=1:P+=(self.common_halfphase-1)*(P[0]+P[1])[None,:,:]/2
            strength=abs(ch)/M
            if strength:
                ph=ch/abs(ch)
                s=np.ascontiguousarray(A*(strength/np.sqrt(2)));i=s.copy()
                p=np.ascontiguousarray(P*(strength*ph))
                kernel().propagate(s.size,s,i,p,1)
                A=s*(np.sqrt(2)/strength);P=p/(strength*ph)
            A=self.shift(A,self.df);P=self.shift(P,self.dp)
            if self.common_halfphase!=1:P+=(self.common_halfphase-1)*(P[0]+P[1])[None,:,:]/2
        return self.shift(A,self.pre_f),self.shift(P,self.pre_p)
    def flow(self,x,mean=None,store=None,cold=True,train=False):
        ns=self.ns
        s=np.stack([waveform(x[:,c],self.modes[c]-35,ns) for c in self.cols],axis=1)*self.slot*self.norm
        i=np.zeros_like(s);ret=[];pay=0.;dip=0.;tot=0.;sources_free=0.;common=0.
        for t,mask in enumerate(self.masks):
            locs=(np.arange(8)-t)%8;iwork=i[:,locs]
            pin=mask if cold or store is None else mask+self.retained*self.return_amp*(store[t]-mean[t])
            drive=mask if cold or mean is None else mask-self.retained*self.return_amp*mean[t]
            den=(1-self.retained**2) if self.reads>1 else 1.
            pay+=2*norms(drive)/ns/self.arm_slope/.25/den
            sources_free+=2*norms(mask)/ns/self.arm_slope/.25
            pin=np.broadcast_to(pin,s.shape)
            lows=np.stack((s+iwork,s-iwork))/np.sqrt(2)
            highs=np.stack((pin,-pin*np.exp(1j*self.pump_err)))
            low,high=self.arm(lows,highs)
            a,c=low
            b,d=high
            s=(a*self.real_r[0]+c*self.real_r[1])/np.sqrt(2)
            i[:,locs]=(a*self.real_r[0]-c*self.real_r[1])/np.sqrt(2)
            # Passive high-frequency sum port extracts the programmed difference.
            # Common-mode parasitic SHG leaves through the other coupler port.
            wret=(b-d*np.exp(-1j*self.pump_err))/2
            wcommon=(b+d*np.exp(-1j*self.pump_err))/2
            tot+=norms(pin);dip+=norms(pin)-norms(wret);common+=norms(wcommon)
            ret.append(np.mean(wret,axis=0) if train else wret)
            if t!=7:s*=self.hop;i*=self.hop
        iy=np.fft.fft(i,axis=-1)/ns
        output=np.zeros_like(x,dtype=complex);oob_energy=0.
        # Raw idler at every periodic router port passes all bins of that residue.
        # A terminal wide 64-coordinate aperture is required to eliminate distant
        # nonlinear products. Count in-hull holes + out-of-hull power explicitly.
        allf=np.fft.fftfreq(ns,1/ns)+35
        for j,rr in enumerate(self.rows):
            ix=(self.modes[rr]-35)%ns
            output[:,rr]=iy[:,j,ix]
            other=(np.round(allf).astype(int)%9==j);other[ix]=False
            oob_energy+=norms(iy[:,j,other])
        gain_scale=self.slot*np.sqrt(self.g)/self.norm
        out=output*gain_scale
        return out,np.asarray(ret),dict(pump_source_this_pj=pay,fresh_pump_source_pj=sources_free,
            pump_depleted_fraction=dip/tot,common_pump_dump_fraction=common/tot,
            oob_idler_normalized=oob_energy*gain_scale**2/len(x))

def evaluate(c):
    d=NativePair(**c);rng=np.random.default_rng(c.get('seed',552)+32)
    tr=rng.uniform(-np.sqrt(3),np.sqrt(3),(3,64))
    _,mu,_=d.flow(tr,train=True)
    trials=[]
    w=d.w;kind=c.get('kind','dense');br=d.br
    for name in ('ordinary','ones','weak'):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,64))
        if name=='ones':x[:]=1.
        if name=='weak':x*=.1
        yy=x@w.T;out,store,e=d.flow(x)
        z=rng.uniform(-np.sqrt(3),np.sqrt(3),x.shape) if name=='ordinary' else x
        zy=z@w.T;iout,_,ew=d.flow(z,mu,store,cold=False)
        target=norms(zy)/len(z);err=norms(iout-zy)/len(z)
        mean=np.vdot(zy,iout)/max(norms(zy),1e-25)
        amp=norms(iout)/len(z)*br*PHOTON*(1-1/d.g)/SOA
        pump=(e['pump_source_this_pj']+(d.reads-1)*ew['pump_source_this_pj'])/d.reads
        ase=64*(d.g-1)/br
        trials.append(dict(name=name,target_energy=target,field_error=float(np.sqrt(err/max(target,1e-12))),
            absolute_error=float(np.sqrt(err/64)),minimum_quantum_rms=float(np.sqrt((err+ase)/max(target,1e-12))),
            aggregate_projection_db=float(20*np.log10(max(abs(mean),1e-20))),amp_wall_pj=amp,
            retained_pump_wall_pj=pump,physical_fresh_pump_wall_pj=ew['fresh_pump_source_pj'],
            all_optical_modal_rail_fj_per_MAC=(amp+pump)*1000/4096,
            accepted_oob_to_target=ew['oob_idler_normalized']/max(target,1e-12),
            optical_state_after_one_return=ew))
    return dict(config=c,nominal_peak_slope_per_arm=d.arm_slope,min_pair_amplitude=d.min_abs,
        W_weighted_inverse_power=d.mean_inverse,largest_entry_inv=d.max_inv,panels=trials)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profile',default='fit-0');p.add_argument('--mult',type=int,default=1)
    a=p.parse_args();print(json.dumps(evaluate({'profile':a.profile,'mult':a.mult}),indent=2))
