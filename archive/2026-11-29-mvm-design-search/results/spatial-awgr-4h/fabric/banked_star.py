"""H native buses, F=m² coincident frequencies per bus, Hm cooperative DFG guides.

Every (output bus,input bus) block is independently programmed. The same guide
bank and stationary idler accumulators combine all H inputs before each bus is
emitted. Full native fields propagate through the next independently set stage.
"""
import argparse,json,math,sys
from functools import cached_property
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'results/monarch-8x8-1h/system'))
sys.path.insert(0,str(HERE.parent/'monarch'))
from packet import propagate,HPJ,jitter
from tile_packet import make_w,band,group_delay
from wrappers import rotation
from native_window import envelope


def config(h=2,m=8,g=8,pitch=25.,tours=1,schedule='site-skew'):
    F=m*m*tours
    return dict(banks=h,m=m,partial=g,pitch=pitch,tours=tours,schedule=schedule,bright=180000.,slope=.032,reads=96,
                gain_db=28.,trim_db=.6,cap_db=31.,sat_pj=35.,nsp=1.,lap_db=.15,idler_db=.15,
                port_db=1.4,u_ret=.84,return_db=1.08,ret_phase=.006,lap_phase=.006,
                xt_db=25.,device_seed=701,edge_ps=1.5,gate_db=.04,return_jitter_fs=3.,
                isolation_db=40.,facet_offset=.7,facet_jitter=.03,reset_db=40.,clear_slots=1,
                band_pad=4.,band_order=6,fit_steps=8,fit_reg=.035,fit_guard=0,walk_ps=.15,idler_walk_ps=0.,
                distributed=True,steps=3,slices=4,noise=True,source_vacuum=True,clock_ps=200.,
                nr_streams=2,issue_ps=(h*m*tours+1)*100.,fs=F*h*math.ceil(6/h),pad=1,chirp=0.,
                output_shutter_ps=.5,gate_margin_ps=0.,phase_center=True)


class NativeBanks:
    def __init__(self,c,w,device):
        self.device_seed=device
        self.c=c;self.h=h=c['banks'];self.m=m=c['m'];self.tours=d=c.get('tours',1);self.walk=c.get('schedule')=='uniform-walk'
        self.stationary=c.get('clock_route')=='stationary-banks';self.L=c.get('local_lanes',m//h) if self.stationary else m
        if self.stationary:m=self.m=h*self.L
        self.f=F=c.get('native_lines',m*m*d);self.n=n=h*F;self.sites=S=h*m
        self.passes=(F//self.L+c.get('extra_visits',0)) if self.stationary else self.sites*d
        self.walk_den=c.get('walk_bins',F) if self.stationary else n;self.g=g=c['partial'];self.FS=fs=c['fs'];self.span=2*c['pad']+1;ns=self.span*fs
        if self.stationary and (F%self.L or self.L%g):raise ValueError('Stationary routes require a complete set of working groups and temporal phases.')
        self.ss=c.get('signal_hop',1);self.istep=c.get('idler_hop',0)
        self.reflective=c.get('clock_route')=='reflective'
        if not self.stationary and ((self.ss-self.istep-1)%S or (self.istep and not self.walk)):
            raise ValueError('This compiler uses a one-site relative hop and a uniform walk for rotating idlers.')
        site=np.arange(S)
        if self.reflective and (S%2 or (h%2 and h!=1) or not self.walk):
            raise ValueError('The reflective layout requires an even working-site count and even H or H=1.')
        self.smap=(site+(1 if self.reflective else self.ss))%S
        self.imap=(-site if self.reflective else site+self.istep)%S
        if self.stationary:self.smap=site;self.imap=site
        if self.reflective and 'junction_partner' in c:
            partner=np.asarray(c['junction_partner'],int);wiring=np.asarray(c['common_wiring_post'],int)
            if not (partner.shape==wiring.shape==(S,) and np.array_equal(np.sort(wiring),site) and np.array_equal(partner[partner],site)):
                raise ValueError('A conditional layout requires a pairing involution and a bijective postwire.')
            self.smap=wiring[partner];self.imap=wiring
        self.pre_s=np.argsort(self.smap);self.pre_i=np.argsort(self.imap)
        self.s_path=[site];self.i_path=[site]
        for k in range(self.passes):
            self.s_path.append(self.smap[self.s_path[-1]]);self.i_path.append(self.imap[self.i_path[-1]])
        self.s_path=np.stack(self.s_path);self.i_path=np.stack(self.i_path);self.final_sites=self.i_path[self.passes-1]
        self.first_meet=np.full((S,S),-1,int)
        for k in range(0 if self.stationary else S):
            logical_output=np.argsort(self.i_path[k])[self.s_path[k]]
            self.first_meet[logical_output,site]=k
        if not self.stationary and np.any(self.first_meet<0):raise ValueError('Spatial stream rotation failed all-pairs coverage.')
        self.ns=ns;self.sl=slice(c['pad']*fs,(c['pad']+1)*fs);self.grid=np.arange(F);self.samp=np.arange(fs)/fs
        if g not in range(1,9) or (not self.stationary and (m>8 or m%g or fs%(m*m))) or (self.stationary and fs%F) or fs<3*F:raise ValueError('Use at most eight-way native inlet/combiner and exact subperiod sampling.')
        if d>1 and not self.walk:raise ValueError('Extra tours require an explicit physical phase progression.')
        self.freq=np.fft.fftfreq(ns)*fs;self.walk_transfer=np.exp(-2j*np.pi*self.freq/self.walk_den);self.u=np.arange(ns)/fs-c['pad'];self.modes=np.arange(S)//h if self.walk else np.arange(S)%m
        self.bank=np.arange(S)%h if self.walk else np.arange(S)//m
        self.delays=np.zeros(m) if self.walk else np.arange(m)/F
        self.span_delay=(self.passes-1)/self.walk_den if self.walk else self.delays[-1]
        self.slot_delays=self.delays[self.modes];self.delts=np.rint((self.slot_delays-np.roll(self.slot_delays,1))*fs).astype(int)
        self.port=10**(-c['port_db']/40);self.bright=c['bright'];self.slope=c['slope']*c['pitch']/25.;self.norm=np.sqrt(2*HPJ*self.bright*self.slope)
        self.gain=10**(c['gain_db']/10);self.ds=10**(-c['lap_db']/20);self.di=10**(-c['idler_db']/20)
        self.final_return=bool(self.stationary and c.get('physical_final_return',False))
        self.last_ds=10**(-c.get('last_signal_return_db',c['lap_db'])/20) if self.final_return else 1.
        self.last_di=10**(-c.get('last_idler_return_db',c['idler_db'])/20) if self.final_return else 1.
        self.ramp=c['u_ret']*10**(-c['return_db']/20);self.ret_in=np.sqrt(1-c['u_ret']**2)
        self.chirp=np.exp(1j*c['chirp']*self.grid**2);choose=(.5*(1/self.L-self.span_delay) if c['phase_center'] else 0.)
        self.uclock=round(fs*choose)/fs
        self.native_win=envelope((np.arange(fs)+.5)/fs,c);self.native_gate=self.native_win/np.max(self.native_win) if c.get('shape_output_shutter',False) else np.ones(fs)
        self.pump_u=np.arange(-c['fit_guard'],2*F-1+c['fit_guard']);self.pumpwin=(self.u>=0)&(self.u<1)
        self.core_bins=np.arange(F);self.bw=(F-1)/2+c['band_pad'];self.out_h=band(self.freq,F,self.bw,c['band_order'],group_delay(self.bw,c['band_order']))
        self.out_native_h=self.out_h[(self.core_bins*self.span)%ns]
        rng=np.random.default_rng(device);self.mix=[]
        for b in range(h):
            a=rng.normal(size=(g,g))+1j*rng.normal(size=(g,g));a=a-a.conj().T;np.fill_diagonal(a,0)
            if g>1:a*=10**(-c['xt_db']/20)/np.sqrt(np.mean(abs(a[~np.eye(g,dtype=bool)])**2))
            self.mix.append(np.linalg.solve(np.eye(g)-.5*a,np.eye(g)+.5*a))
        self.mix=np.stack(self.mix);self.star_phase=np.exp(1j*rng.normal(0,c.get('star_phase',.03),S)).reshape(h,m)
        # End-to-end mode gain is split across input and output facets. Include
        # real same-frequency passive signal bleed in the arbitrary signed W.
        self.static_facet=np.exp(1j*(.67*np.arange(S)+rng.normal(0,.03,S)))
        self.terminal_phase=np.exp(1j*(.31*np.arange(S)+rng.normal(0,.02,S)))
        self.terminal_eps=10**(-c.get('terminal_s_leak_db',320.)/20)
        if self.reflective:
            from reflective import ConditionalSwap
            self.junction=ConditionalSwap(self,c.get('junction_seed',device+7321))
        fs_to_period=c['pitch']*1e-6
        # Optical carrier phase is independently trimmed at the comb center.
        # The group-delay slopes across the band remain explicit physical errors.
        self.known_s=rng.normal(0,c.get('as_built_signal_fs',0.),S)*fs_to_period+c.get('walk_scale_error',0.)/self.walk_den
        self.known_i=rng.normal(0,c.get('as_built_idler_fs',0.),S)*fs_to_period
        if c.get('as_built_common_fs'):
            common=rng.normal(0,c['as_built_common_fs'],S)*fs_to_period;self.known_s+=common;self.known_i+=common
        if c.get('static_group_delay_trim_fs') is not None:
            # A measured differential setting is physically trimmed with a
            # finite residual. The common travel time stays present per guide.
            self.known_s=self.known_i+rng.normal(0,c['static_group_delay_trim_fs'],S)*fs_to_period
        self.contra=None
        if c.get('counterpropagating',False):
            if not self.stationary:raise ValueError('Bidirectional packing requires stationary local rings.')
            from duplex import CoupledDirections
            self.contra=CoupledDirections(self,device)
            self.contra.synchronize(self.known_s);self.contra.synchronize(self.known_i)
        self.actual_s=self.known_s+rng.normal(0,c.get('temperature_signal_fs',0.),S)*fs_to_period
        self.actual_i=self.known_i+rng.normal(0,c.get('temperature_idler_fs',0.),S)*fs_to_period
        if c.get('temperature_common_fs'):
            common=rng.normal(0,c['temperature_common_fs'],S)*fs_to_period;self.actual_s+=common;self.actual_i+=common
        self.gdd_s=np.broadcast_to(c.get('return_signal_gdd_ps2',0.),(S,)).copy()
        self.gdd_i=np.broadcast_to(c.get('return_idler_gdd_ps2',0.),(S,)).copy()
        if not c.get('calibrate_static_delays',True):self.known_s*=0;self.known_i*=0
        self.out_align=(self.passes-1+int(self.final_return))*self.known_i.copy() if self.stationary and c.get('retime_extracted_guides') else np.zeros(S)
        omega=-2j*np.pi*(self.freq-(self.f-1)/2)
        self.has_curve=bool(np.any(self.gdd_s) or np.any(self.gdd_i) or c.get('return_signal_higher_poly') or c.get('return_idler_higher_poly'))
        self.s_drift=np.exp(self.actual_s[:,None]*omega-1j*self.return_curvature(self.freq,True))
        self.i_drift=np.exp(self.actual_i[:,None]*omega-1j*self.return_curvature(self.freq,False))
        self.static_dispersive=np.any(self.actual_s) or np.any(self.actual_i) or self.has_curve
        self.weight_omega=2*np.pi*c['pitch']/1000*(self.freq-(self.f-1))
        self.fiber_GDD=c.get('external_return_gdd_ps2',0.)
        if c.get('fiber_gvd_ps2_per_km') is not None:
            self.fiber_length_m=.000299792458/max(1.,c.get('pump_fiber_ng',1.47))*max(0.,c['issue_ps']-c.get('pump_onsite_return_ps',45.))
            self.fiber_GDD+=self.fiber_length_m/1000*c['fiber_gvd_ps2_per_km']*(1-c.get('fiber_gdd_compensation',0.))
        self.static_fiber_h=np.exp(-.5j*self.fiber_GDD*self.weight_omega**2)
        if c.get('defer_program',False):return
        if self.walk:
            if self.stationary:
                from stationary import compile_stationary
                self.make_program=compile_stationary
            elif self.reflective:
                from reflective import compile_reflective
                self.make_program=compile_reflective
            else:
                from walk_program import compile_walk
                self.make_program=compile_walk
            self.make_program(self,w)
            if c.get('model_fit',0):
                from loaded_program import predistort
                predistort(self,w)
        else:self.compile(w)
        if c.get('wavefit',0) and not getattr(self,'coupon',None):
            from wavefit import fit
            fit(self,w,c['wavefit'])

    def station(self,b,q):return q*self.h+b if self.walk else b*self.m+q

    def bankview(self,x):
        v=len(x)
        if self.stationary:return x.reshape(v,self.h,self.m,-1)
        return x.reshape(v,self.m,self.h,-1).transpose(0,2,1,3) if self.walk else x.reshape(v,self.h,self.m,-1)

    def return_curvature(self,local_bins,signal):
        f=(np.asarray(local_bins)-(self.f-1)/2)*self.c['pitch']/1000
        gdd=self.gdd_s if signal else self.gdd_i
        hold=.5*gdd[:,None]*(2*np.pi*f)**2
        co=self.c.get('return_signal_higher_poly' if signal else 'return_idler_higher_poly')
        if co:hold+=np.polynomial.polynomial.polyval(f,co)
        return hold

    def next_signal_slot(self,s):
        if self.FS%self.walk_den==0:return np.roll(s,self.FS//self.walk_den,axis=-1)
        return np.fft.ifft(np.fft.fft(s,axis=-1)*self.walk_transfer,axis=-1)
    def route(self,s,i):
        if self.stationary:return s,i
        if self.reflective:return self.junction.forward(s,i)
        return s[:,self.pre_s],i[:,self.pre_i]

    def lock_external_return(self,means):
        if not self.c.get('lock_return_phase'):return
        masks=np.asarray(self.pumps);sp=np.fft.fft(np.asarray(means),axis=-1)
        feedback=np.fft.ifft(sp*self.static_fiber_h,axis=-1)
        scalar=np.sum(masks.conj()*feedback,axis=(0,2))
        self.static_fiber_h=self.static_fiber_h*np.exp(-1j*np.angle(scalar))[:,None]

    def encode(self,x):
        p=np.zeros((len(x),self.h,self.ns),complex);spec=np.zeros((len(x),self.h,self.FS),complex)
        spec[:,:,:self.f]=x.reshape(-1,self.h,self.f)*self.chirp
        p[:,:,self.sl]=np.fft.ifft(spec,axis=2)*self.FS*self.native_win;return p

    def decode(self,y):return (np.fft.fft(y[:,:,self.sl]/self.native_win,axis=2)[:,:,:self.f]/(self.FS*self.chirp)).reshape(len(y),self.n)

    def basis(self,b,finite):
        m,g,F=self.m,self.g,self.f;t=self.samp;z=self.grid;edge=self.c['edge_ps']*self.c['pitch']/1000
        mix=self.mix[b]@(np.exp(2j*np.pi*np.outer(np.arange(g),np.arange(g))/g)/g)
        H=np.empty((self.FS,F,m,m),complex)
        for q in range(m):
            for a in range(m):
                spec=np.zeros((self.FS,F),complex)
                for j in range(g):
                    d=self.delays[q]+self.uclock+j/g+(a//g)/m
                    lag=np.exp(-2j*np.pi*z*d)
                    if finite:
                        u=t-d;splice=np.where(u<0,np.cos(rotation(u,edge)),np.sin(rotation(u,edge)))
                        gp=t-self.delays[q];capture=np.sin(rotation(gp+self.delays[-1],edge))*np.cos(rotation(gp-1,edge));weight=splice*capture
                        spec+=weight[:,None]*lag*mix[a%g,j]
                    else:spec+=lag*mix[a%g,j]
                H[:,:,q,a]=spec.conj()/np.sqrt(m//g)/np.sqrt(m)
        return H.reshape(self.FS,F,F)

    def direct_bleed(self):
        m,F,h,S=self.m,self.f,self.h,self.sites;z=self.grid
        eps=10**(-self.c['isolation_db']/20);diag=np.sqrt(1-eps**2);ph1=eps*self.static_facet;ph2=-ph1*np.exp(1j*self.c['facet_offset'])
        output=np.zeros((h,h,F),complex)
        for bi in range(h):
            # basis() stores conj(signal)/sqrt(m). At launch, a=q locally.
            bx=self.basis(bi,False)[0].reshape(F,m,m).conj()*np.sqrt(m)
            s=np.zeros((S,F),complex);s[bi*m:(bi+1)*m]=bx[:,np.arange(m),np.arange(m)].T;i=np.zeros_like(s)
            for v in range(S):
                s,i=diag*s-ph1[:,None].conj()*i,ph1[:,None]*s+diag*i
                s,i=diag*s-ph2[:,None].conj()*i,ph2[:,None]*s+diag*i
                if v<S-1:
                    s=np.roll(s,1,axis=0)*np.exp(-2j*np.pi*(self.slot_delays-np.roll(self.slot_delays,1))[:,None]*z)*self.ds;i*=self.di
            combined=np.einsum('hq,hqf->hf',self.star_phase,i.reshape(h,m,F))/np.sqrt(m)
            output[:,bi]=combined*self.port**2*np.sqrt(self.gain)/np.sqrt(2)*self.out_native_h
        return output

    def compile(self,w):
        c=self.c;h,m,S,F,fs=self.h,self.m,self.sites,self.f,self.FS
        wt=w.reshape(h,F,h,F).transpose(0,2,1,3).astype(complex).copy()
        if c['isolation_db']<150:
            bleed=self.direct_bleed()
            for bo in range(h):
                for bi in range(h):wt[bo,bi,np.arange(F),np.arange(F)]-=bleed[bo,bi]
        self.pumps=np.zeros((S,S,self.ns),complex);norms=[];fit=[]
        keep=self.pump_u%fs;mid=(F-1)/2;gb=(~np.isin(np.arange(fs),keep))
        for bi in range(h):
            ideal=self.basis(bi,False)[0];finite=self.basis(bi,True) if c['fit_steps'] else None
            for bo in range(h):
                # Each (q,a) coefficient belongs to the unique global launch
                # slot v=(b_out*m+q - (b_in*m+a)) mod Hm.
                q,a=np.indices((m,m));site=bo*m+q;t=(site-bi*m-a)%S
                trans=self.ds**t*self.di**(S-1-t)
                optical=ideal*(self.star_phase[bo,:,None]*trans).ravel()[None,:]
                _,sval,_=np.linalg.svd(optical,full_matrices=False)
                if sval.min()<1e-8:raise ValueError('Ill-conditioned native bank.')
                u=self.pump_u;r=u[:,None]-self.grid;valid=(r>=0)&(r<F);rr=r.clip(0,F-1)
                pm=np.sinc(.001*c['pitch']*((self.grid[None,:]-mid)*c['walk_ps']+(rr-mid)*(c['walk_ps']-c['idler_walk_ps'])))
                goal=np.where(valid,wt[bo,bi,rr,self.grid]*self.chirp[rr]*self.chirp[None,:]/(pm*self.out_native_h[rr]),0.)
                wave=np.zeros((fs,F),complex);wave[keep]=np.linalg.solve(optical,goal.T).T
                time=np.fft.ifft(wave,axis=0)*fs
                if finite is not None:
                    ff=finite*(self.star_phase[bo,:,None]*trans).ravel()[None,None,:]
                    rhs=np.einsum('ij,tj->ti',optical,time);old=time.copy();reg=c['fit_reg'];norm=float(np.max(np.sum(abs(ff.conj().transpose(0,2,1)@ff),axis=-1)))
                    for it in range(c['fit_steps']):
                        residual=rhs-np.einsum('tij,tj->ti',ff,time)
                        grad=np.einsum('tij,ti->tj',ff.conj(),residual)-reg*(time-old)
                        z=np.fft.fft(time+grad/(norm+reg),axis=0);z[gb]=0;time=np.fft.ifft(z,axis=0)
                    fit.append(float(np.linalg.norm(rhs-np.einsum('tij,tj->ti',ff,time))/np.linalg.norm(rhs)))
                time*=np.sqrt(2)/(np.sqrt(self.gain)*self.port**2)
                for loc in range(m):
                    for group in range(m):
                        self.pumps[t[loc,group],bo*m+loc,self.sl]=time[:,loc*m+group]
                norms.append(float(np.linalg.norm(time)**2/fs))
        self.fit_history=fit;self.total_launch_optical_pj=sum(norms)/self.slope

    def ingress(self,native):
        c=self.c;v=len(native);m,h,g,fs,S=self.m,self.h,self.g,self.FS,self.sites;p=self.c['pad']*fs
        edge=c['edge_ps']*c['pitch']/1000;ph=self.samp;duplicated=np.zeros_like(native);payload=native[:,:,self.sl]
        if c.get('carry_native_tails'):
            # Both physical splitter branches see the entire previous optical
            # field, including finite shutter extinction outside native T.
            duplicated=(np.roll(native,-fs,axis=-1)*np.cos(rotation(self.u,edge))+native*np.sin(rotation(self.u,edge)))/np.sqrt(2)
        else:
            duplicated[:,:,p-fs:p]=payload*np.cos(rotation(ph-1,edge))/np.sqrt(2)
            duplicated[:,:,p:p+fs]=payload*np.sin(rotation(ph,edge))/np.sqrt(2)
        a=np.exp(2j*np.pi*np.outer(np.arange(g),np.arange(g))/g)/g
        paths=np.stack([np.roll(duplicated,j*fs//g,axis=-1) for j in range(g)],axis=2)
        grouped=np.einsum('haj,vhjt->vhat',self.mix@a,paths,optimize=True)
        entrance=np.empty((v,S,self.ns),complex)
        if self.stationary:
            for bo in range(h):
                for bi in range(h):
                    for a in range(self.L):
                        pos=(bo*h+bi)*self.L+a;delay=self.uclock+(a//g)/self.L
                        entrance[:,pos]=np.roll(grouped[:,bi,a%g],round(delay*fs),axis=-1)/np.sqrt(h*self.L/g)
            win=np.sin(rotation(self.u+self.span_delay,edge))*np.cos(rotation(self.u-1,edge))
            if self.contra and c.get('physical_duplex_aperture'):
                win=self.contra.aperture(self.u[:,None],-self.span_delay,1.,np.arange(S)).T
            return entrance*win*self.norm*self.port
        for b in range(h):
            for q in range(m):
                offset=self.delays[q]+self.uclock+(q//g)/m
                site=self.station(b,q)
                entrance[:,site]=np.roll(grouped[:,b,q%g],round(offset*fs),axis=-1)/np.sqrt(m//g)
                tt=self.u-self.delays[q]
                entrance[:,site]*=np.sin(rotation(tt+self.span_delay,edge))*np.cos(rotation(tt-1,edge))
        return entrance*self.port*self.norm

    def one_mix(self,s,i,p):
        c=self.c
        if not c['distributed']:
            propagate(s.size,s,i,p,c['steps']);return
        k=c['slices'];freq=self.freq;mid=(self.f-1)/2;delta=.001*c['pitch']
        ip=np.exp(-1j*np.pi*(freq-mid)*delta*c['idler_walk_ps']/k)
        pp=np.exp(-1j*np.pi*(freq-2*mid)*delta*c['walk_ps']/k)
        def shift(z,phase):return np.fft.ifft(np.fft.fft(z,axis=-1)*phase,axis=-1)
        i[:]=shift(i,ip**-k);p[:]=shift(p,pp**-k)
        for j in range(k):
            i[:]=shift(i,ip);p[:]=shift(p,pp);s/=k;i/=k;p/=k
            sub=c.get('rk_substeps',1)
            if c.get('adaptive_rk',False):
                peak=max(np.max(abs(s)),np.max(abs(i)),np.max(abs(p)))
                if not np.isfinite(peak) or peak>c.get('max_scaled_interaction',120.):raise ValueError('Local nonlinear interaction exceeds the verified finite-step domain.')
                sub=max(sub,math.ceil(peak/.28))
            propagate(s.size,s,i,p,sub);s*=k;i*=k;p*=k;i[:]=shift(i,ip);p[:]=shift(p,pp)
        i[:]=shift(i,ip**-k);p[:]=shift(p,pp**-k)

    def flow(self,x,ret,mean,rng,training=False):
        c=self.c;v=len(x);m,S,fs=self.m,self.sites,self.FS
        s=self.ingress(x);i=np.zeros_like(s);energy=incident=left=outside=overlap=0.;new=[]
        def vac():return self.norm*np.sqrt(fs/(2*self.bright))*(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))
        if c['source_vacuum'] and not training:s+=vac()
        prev=getattr(self,'carry',None)
        if prev is not None and not training and prev[0].shape==s.shape:
            eps=10**(-c['reset_db']/10);s+=eps*prev[0];i+=eps*prev[1]
        fac=10**(-c['isolation_db']/20);diag=np.sqrt(1-fac**2);z1=(fac*self.static_facet)[None,:,None]
        for t,mask in enumerate(self.pumps):
            if c.get('mirror_flip_each_visit') and self.contra:self.contra.face(t)
            if ret is None:
                base=mask;p=np.broadcast_to(mask,(v,S,self.ns)).copy()
            else:
                predicted=mean[t];actual=ret[t];tb=c.get('pump_return_jitter_fs',0.);gd=c.get('external_gdd_drift_ps2',0.)
                if self.fiber_GDD or tb or gd or c.get('lock_return_phase'):
                    H=self.static_fiber_h
                    predicted=np.fft.ifft(np.fft.fft(predicted,axis=-1)*H,axis=-1)
                    slope=rng.normal(0,tb/1000,(v,S,1)) if tb else 0.
                    curve=rng.normal(0,gd,(v,S,1)) if gd else 0.
                    hf=H*np.exp(-1j*self.weight_omega*slope-.5j*self.weight_omega**2*curve)
                    actual=np.fft.ifft(np.fft.fft(actual,axis=-1)*hf,axis=-1)
                base=mask-self.ramp*predicted
                if c.get('clip_topup_to_window',False):base*=self.pumpwin
                p=self.ramp*actual*jitter((v,S,1),rng,c['ret_phase'])+base
            tap=c.get('pump_tap',1.);bypass=10**(-c.get('bypass_separate_db',0.)/20);used=10**(-c.get('used_pump_separate_db',0.)/20)
            if not 0<tap<=1:raise ValueError('Pump tap power fraction must be in (0,1].')
            drive=base if c['reads']==1 else base/(self.ret_in*np.sqrt(tap))
            before=p.copy() if tap<1 else None
            energy+=np.sum(abs(drive)**2)/fs;incident+=np.sum(abs(p)**2)/(v*fs)
            if c.get('check_pump_window'):
                outside+=np.sum(abs(p[:,:,~self.pumpwin])**2)/(v*fs)
                margin=max(0.,(c['clock_ps']/c['nr_streams']*c['pitch']/1000-1)/2)
                conflict=(self.u < -margin)|(self.u >= 1+margin)
                overlap+=np.sum(abs(p[:,:,conflict])**2)/(v*fs)
            s,i=diag*s-z1.conj()*i,z1*s+diag*i
            s=np.ascontiguousarray(s);i=np.ascontiguousarray(i);p=np.ascontiguousarray(p)
            if self.contra:self.contra.plane(s,i,p,0,None if training else rng);self.contra.mixed(s,i,p)
            self.one_mix(s,i,p)
            if self.contra:self.contra.mixed(s,i,p);self.contra.plane(s,i,p,1,None if training else rng)
            z2=-z1*np.exp(1j*c['facet_offset'])*jitter((v,S,1),rng,0 if training else c['facet_jitter'])
            s,i=diag*s-z2.conj()*i,z2*s+diag*i
            left+=np.sum(abs(p)**2)/(v*fs)
            # Guide-equivalent field of a lossless splitter and reciprocal
            # bypass recombiner. Cold-fill/steady-state source energy is
            # separately increased by 1/tap. The external common loop loss
            # is still paid on the next visit through self.ramp.
            resident=((1-tap)*bypass*before+tap*used*p) if tap<1 else used*p
            new.append(resident.mean(axis=0) if training else resident)
            if t<self.passes-1:
                s,i=self.route(s,i)
                if self.walk:
                    s=self.next_signal_slot(s)
                else:
                    for b,offset in enumerate(self.delts):s[:,b]=np.roll(s[:,b],offset,axis=-1)
                s*=self.ds;i*=self.di
                if self.static_dispersive:
                    s=np.fft.ifft(np.fft.fft(s,axis=-1)*self.s_drift,axis=-1)
                    i=np.fft.ifft(np.fft.fft(i,axis=-1)*self.i_drift,axis=-1)
                if not training:
                    s*=jitter((v,S,1),rng,c['lap_phase']);i*=jitter((v,S,1),rng,c['lap_phase'])
                    if c['return_jitter_fs']:
                        scale=c['return_jitter_fs']*c['pitch']*1e-6;omega=-2j*np.pi*(self.freq-(self.f-1)/2)
                        common_fraction=c.get('common_timing_fraction',0.)
                        common=rng.normal(0,scale*np.sqrt(common_fraction),(v,S,1)) if common_fraction else 0.
                        def tw(a):return np.fft.ifft(np.fft.fft(a,axis=-1)*np.exp((common+rng.normal(0,scale*np.sqrt(1-common_fraction),(v,S,1)))*omega),axis=-1)
                        s=tw(s);i=tw(i)
                    if c['source_vacuum']:s+=np.sqrt(1-self.ds**2)*vac()
        if self.final_return:
            s=self.next_signal_slot(s)*self.last_ds;i*=self.last_di
            if self.static_dispersive:
                s=np.fft.ifft(np.fft.fft(s,axis=-1)*self.s_drift,axis=-1)
                i=np.fft.ifft(np.fft.fft(i,axis=-1)*self.i_drift,axis=-1)
            if not training:
                s*=jitter((v,S,1),rng,c['lap_phase']);i*=jitter((v,S,1),rng,c['lap_phase'])
        self.carry=None if training else self.route(s,i)
        read=np.sqrt(1-self.terminal_eps**2)*i+self.terminal_eps*self.terminal_phase[None,:,None]*s
        if np.any(self.out_align):
            restoration=np.exp(2j*np.pi*(self.freq-(self.f-1)/2)*self.out_align[:,None])
            read=np.fft.ifft(np.fft.fft(read,axis=-1)*restoration,axis=-1)
        physical_gate=self.contra and c.get('physical_duplex_aperture')
        if physical_gate:
            floor=10**(-c['reset_db']/10)
            opened=self.contra.aperture(self.u[:,None],0.,1.+self.span_delay+(1/self.walk_den if self.final_return else 0.),np.arange(S)).T
            read*=np.sqrt(floor+(1-floor)*opened**2)
        out=np.einsum('hq,vhqt->vht',self.star_phase,self.bankview(read[:,self.final_sites]))*self.port/(self.norm*np.sqrt(m))
        if c.get('carry_native_tails') and not physical_gate:
            edge=c['edge_ps']*c['pitch']/1000
            extra=.5*edge
            last_s=1/self.walk_den if self.final_return else 0.
            opened=np.sin(rotation(self.u+extra,edge))*np.cos(rotation(self.u-1-self.span_delay-last_s-extra,edge))
            floor=10**(-c['reset_db']/10)
            out*=np.sqrt(floor+(1-floor)*opened**2)
        elif not physical_gate:out[:,:,~self.pumpwin]=0
        cold_to_direct=((1-c['u_ret']**2)*c.get('pump_tap',1.) if c['reads']>1 else 1.)
        return out,new,dict(pump=energy/(.25*self.slope),direct_launch=float(energy*cold_to_direct/(.25*self.slope)),depletion=(incident-left)/max(1e-20,incident),
            outside_pump_window=outside/max(1e-20,incident),beyond_assigned_pump_slot=overlap/max(1e-20,incident))

    def amplifier(self,raw,state,rng):
        c=self.c;gain=np.exp(state)[:,:,None];sat=c['sat_pj'];e=abs(raw)**2*self.bright*HPJ/self.FS
        acc=np.cumsum(e,axis=2);out=sat*np.log1p(gain*np.expm1(acc/sat));delta=out[:,:,-1]-acc[:,:,-1]
        ge=np.maximum(1.,np.divide(np.diff(out,axis=2,prepend=0),e,out=np.broadcast_to(gain,e.shape).copy(),where=e>1e-16))
        max_log=min(c['gain_db']+c['trim_db'],c['cap_db'])*np.log(10)/10
        state=max_log+(state-delta/sat-max_log)*.35**(c['issue_ps']/1200)
        clean=np.fft.ifft(np.fft.fft(raw*np.sqrt(ge),axis=2)*self.out_h,axis=2)
        sigma=np.sqrt(self.FS*c['nsp']*(ge-1)/(2*self.bright));noise=0
        if c['noise']:noise=np.fft.ifft(np.fft.fft(sigma*(rng.normal(size=raw.shape)+1j*rng.normal(size=raw.shape)),axis=2)*self.out_h,axis=2)
        edge=c['output_shutter_ps']*c['pitch']/1000;t=(np.arange(self.FS)+.5)/self.FS
        win=np.sin(np.pi/2*np.minimum(1.,np.minimum(t,1-t)/edge)) if edge else 1.
        win=win*self.native_gate
        if c.get('carry_native_tails'):
            floor=10**(-c.get('output_shutter_er_db',30.)/10)
            shutter=np.full(self.ns,np.sqrt(floor));shutter[self.sl]=np.sqrt(floor+(1-floor)*win**2)
            y=(clean+noise)*shutter;cc=clean*shutter
        else:
            y=np.zeros_like(raw);y[:,:,self.sl]=(clean+noise)[:,:,self.sl]*win
            cc=np.zeros_like(raw);cc[:,:,self.sl]=clean[:,:,self.sl]*win
        spill=float(np.sum(abs(clean[:,:,~self.pumpwin])**2)/max(1e-24,np.sum(abs(cc)**2)))
        ase=self.h*HPJ*c['nsp']*np.mean(ge[:,:,self.sl]-1)*np.sum(abs(self.out_h)**2)/self.span
        return y,cc,state,float(delta.sum(axis=1).mean()/.121),float(ase/.121),spill


def replay(c,seed=91871,calls=8,streams=2,kind='dense',probe='dense'):
    rng=np.random.default_rng(seed);h,m=c['banks'],c['m'];F=c.get('native_lines',m*m*c.get('tours',1));n=h*F
    w=[(np.ones((n,n))/n if kind=='unit-projector' else make_w(rng,n,kind)) for _ in range(2)]
    layers=[NativeBanks(c,ww,c['device_seed']+j) for j,ww in enumerate(w)]
    norm=np.zeros(2);err=np.zeros(2);binerr=np.zeros(2);stats=[[],[]];seen=[[],[]];field_by_call=[[],[]];means=[];returns=[None,None]
    states=[np.full((streams,h),min(c['gain_db']+c['trim_db'],c['cap_db'])*np.log(10)/10) for _ in range(2)]
    for t in layers:
        raw=t.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n)));_,mean,_=t.flow(raw,None,None,rng,True);t.lock_external_return(mean);means.append(mean)
    for it in range(calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(streams,n));x[:]=1 if probe=='aligned' else x
        if probe=='edge':x[:,1:-1]=0
        y=layers[0].encode(x)
        for j,layer in enumerate(layers):
            local=layer.encode(layer.decode(y).conj()@w[j].T);x=x@w[j].T;truth=layer.encode(x)
            pre,ret,k=layer.flow(y,returns[j],means[j],rng);returns[j]=ret if c['reads']>1 else None
            y,zz,states[j],soa,ase,spill=layer.amplifier(pre,states[j],rng)
            squared=np.sum(abs(y-truth)**2,axis=(1,2))/layer.FS;target=np.sum(abs(truth)**2,axis=(1,2))/layer.FS
            err[j]+=squared.sum();norm[j]+=target.sum();binerr[j]+=np.sum(abs(layer.decode(y)-x)**2)
            if np.any(target>1e-18):field_by_call[j].extend(np.sqrt(squared[target>1e-18]/target[target>1e-18]))
            proj=np.sum(zz*local.conj(),axis=(1,2))/np.maximum(1e-24,np.sum(abs(local)**2,axis=(1,2)));seen[j].extend(20*np.log10(np.maximum(1e-15,abs(proj))))
            tail=float(np.sum(abs(y[:,:,~layer.pumpwin])**2)/max(1e-20,np.sum(abs(y)**2)))
            stats[j].append([k['pump'],soa,ase,k['direct_launch'],k['depletion'],spill,k['outside_pump_window'],k['beyond_assigned_pump_slot'],tail])
    score=[]
    for i in range(2):
        a=np.array(stats[i]);L=c['reads'];hot=float(a[1:,0].mean()) if len(a)>1 else None
        if L>1 and hot is None:raise ValueError('Reuse needs at least two actual calls.')
        pump=a[0,0] if L==1 else (a[0,0]+(L-1)*hot)/L;soa=a[:,1].mean();ase=a[:,2].mean()
        relative=norm[i]>1e-18;percall=field_by_call[i]
        score.append(dict(reused_core_fj=(pump+soa+ase)*1000/n**2,fresh_from_same_fields_fj=(a[0,3]+soa+ase)*1000/n**2,
            pump_pj=pump,soa_pj=soa,ase_pj=ase,full_rms=np.sqrt(err[i]/norm[i]) if relative else None,bin_rms=np.sqrt(binerr[i]/norm[i]) if relative else None,
            absolute_field_rms_native_unit=np.sqrt(err[i]/(n*streams*calls)),p95_vector_rms=float(np.quantile(percall,.95)) if percall else None,
            max_vector_rms=float(max(percall)) if percall else None,
            min_local_gain_db=float(min(seen[i])) if relative else None,median_local_gain_db=float(np.median(seen[i])) if relative else None,
            p05_local_gain_db=float(np.quantile(seen[i],.05)) if relative else None,gain_statistic_version=2,
            mean_spill=float(a[:,5].mean()),mean_depletion=float(a[:,4].mean()),mean_pump_occur_outside_window=float(a[:,6].mean()),
            mean_pump_energy_outside_assigned_slot=float(a[:,7].mean()),
            mean_emitted_native_out_of_window_energy=float(a[:,8].mean()),
            weak_fit_rms=layers[i].fit_history,cold_fill_pj=a[0,0],hot_refill_pj=hot,
            external_return_GDD_ps2=layers[i].fiber_GDD,pump_fiber_length_m=getattr(layers[i],'fiber_length_m',None),
            extracted_retimer_range_ps=float(np.ptp(layers[i].out_align)*1000/c['pitch']),max_absolute_retimer_ps=float(np.max(abs(layers[i].out_align))*1000/c['pitch']),
            program_basis=getattr(layers[i],'walk_audit',None),nonlinear_fit=getattr(layers[i],'nonlinear_fit',None),wavefit=getattr(layers[i],'wavefit_history',None)))
    return dict(config=c,seed=seed,kind=kind,probe=probe,calls=calls,streams=streams,n=n,layers=score,
        input_output_rails=h,independent_coords_per_frequency=h,distinct_signal_teeth=F,pump_teeth=2*F-1+2*c['fit_guard'],
        guide_sites=layers[0].sites,active_guide_visits=layers[0].sites*layers[0].passes,dark_clear_visits=layers[0].sites,
        useful_mac_per_active_visit=n**2/(layers[0].sites*layers[0].passes),common_SOA_count=h)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cfg',default='{}');ap.add_argument('--h',type=int,default=2);ap.add_argument('--m',type=int,default=8);ap.add_argument('--g',type=int,default=8);ap.add_argument('--pitch',type=float,default=25.);ap.add_argument('--calls',type=int,default=6);ap.add_argument('--seed',type=int,default=91871);ap.add_argument('--output',type=Path);a=ap.parse_args()
    c={**config(a.h,a.m,a.g,a.pitch),**json.loads(a.cfg)};q=replay(c,a.seed,a.calls)
    if a.output:a.output.write_text(json.dumps(q,indent=1,allow_nan=False)+'\n')
    else:print(json.dumps(q,indent=1,allow_nan=False))
