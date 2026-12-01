"""Two interleaved data packets carry the original and frequency-reflected image.

The data ring has twice the stationary idler ring flight time. A single guided
idler visits the same DFG site twice while one original/image pair successively
passes it. The signal advances after one pair. A real 2N × 2N matrix uses the
same pump spectrum as a complex N × N matrix, with two independent pump slots.
"""
import numpy as np
from twin_band import TwinBand
from local_area import local,delay_area,V_MM_PER_PS


class TemporalTwin(TwinBand):
    def composite(self,raw,rng,training):
        s,i,cost=self.image(raw,rng,training);i=i*self.mirror
        c=self.c;level=10**(-c.get('time_mux_db',.40)/20);mix=10**(-c.get('head_mode_isolation_db',40.)/20);a=np.sqrt(1-mix*mix);z=mix*np.exp(1j*c.get('head_mix_phase',.7))
        return np.stack([(a*s-z.conjugate()*i)*level,(z*s+a*i)*level]),s,cost

    def factor(self,t,b):
        c=self.c;m=self.m;ds=10**(-c.get('lap_db',.15)/20);di=10**(-c.get('idler_lap_db',.10)/20)
        if hasattr(self,'die'):
            from material_tile import cold
            through=self.tap*10**(-cold(self.die)[0]/20)+(1-self.tap)*self.bypass
            ds*=through;di*=through
        return ds**t*di**(2*(m-1-t)+1-b)

    def slot_inputs(self,q):
        return np.array([self.inputs[b,:,(q-t)%self.m].conj()*self.factor(t,b) for t in range(self.m) for b in range(2)])

    def linear_slip_inputs(self,q,unused):
        from material_tile import cold
        here=self.tap*10**(-cold(self.die)[0]/20)
        return self.slot_inputs(q)*self.port*np.sqrt(self.gain)*here

    def flow(self,raw,ret,mean,rng,training=False):
        c=self.c;m=self.m;F=self.fs;v=len(raw);sn,_,mono=self.composite(raw,rng,training);signals=[sn[0].copy(),sn[1].copy()];idl=np.zeros_like(signals[0]);new=[];cost=inc=left=0.
        if c.get('model_clear',False) and hasattr(self,'last_pair') and not training:
            leak=10**(-c['reset_db']/20);signals[0]+=leak*self.last_pair[0];signals[1]+=leak*self.last_pair[1];idl+=leak*self.last_pair[2]
        di=10**(-c.get('idler_lap_db',.10)/20);ds=10**(-c.get('lap_db',.15)/20);r=c['coupler'];alpha=r*10**(-c['pump_db']/20)
        fiber=self.return_filter(v,rng,ret is None) if not training else None
        for t in range(m):
            for b in range(2):
                j=2*t+b;mask=self.pumps[j]
                if ret is None or c['reads']==1:drive=mask;pp=np.broadcast_to(mask,(v,m,F)).copy()
                else:
                    drive=mask-alpha*mean[j];pp=drive+alpha*self.shifted_return(ret[j],fiber)*np.exp(1j*rng.normal(0,c['return_phase'],(v,m,1)))
                cost+=np.sum(abs(drive)**2)/(F*(1-r*r if c['reads']>1 else 1.))
                sig=np.ascontiguousarray(signals[b]);idl=np.ascontiguousarray(idl);pp=np.ascontiguousarray(pp);inc+=np.sum(abs(pp)**2)
                self.evolve(sig,idl,pp);left+=np.sum(abs(pp)**2);new.append(pp.mean(axis=0) if training else pp)
                if t+1<m:sig*=ds*np.exp(1j*rng.normal(0,0. if training else c['lap_phase'],(v,m,1)))
                if t+1<m or b==0:idl*=di*np.exp(1j*rng.normal(0,0. if training else c['lap_phase'],(v,m,1)))
                signals[b]=np.roll(sig,1,axis=1)
        if c.get('model_clear',False) and not training:self.last_pair=(signals[0],signals[1],idl.copy())
        return idl*self.port/self.norm,new,dict(pump_pJ=float(cost/(self.slope*.25)),mono_pJ=mono,depletion=float(1-left/max(1e-30,inc)))


def geometry(c):
    m=c['m'];k=c['k'];n=2*m*k;T=1000/c['pitch'];L=c.get('coupon',{}).get('length_mm',5.);head=c.get('image_length_mm',6.);gate=c.get('gate_mm',1.9);lap=c.get('clock_ps',200.);half=lap/2
    active=L+gate+1.8+3.;minimum=max((active+.5)/V_MM_PER_PS,T+12.)
    pack=c.get('time_pack',1)
    if half/pack<T+12:raise ValueError('Independent temporal packets overlap on the shorter register')
    if half<minimum:raise ValueError('Idler half-ring cannot fit the routed interaction plus switching')
    base=local({**c,'family':'taper','pack':1,'gate_mm':gate,'clock_ps':lap});led=dict(base['ledger']);led['idler_holds']=delay_area(half*V_MM_PER_PS-active,m)
    led['head_nonlinear_guides']=m*head*.25;led['head_wavelength_and_mode_separation']=m*(2*.35+.18+.06);led['head_pump_facets']=2*m*.0381
    led['time_assembly_gates']=m*gate*.25;led['image_delays']=delay_area(half*V_MM_PER_PS,m)
    if c.get('head_echo_segments',1)>1:
        # One full low-band spatial mode converter between sections, a high-
        # band bypass pair and a phase trim at every one of the M stationary heads.
        led['fixed_head_mode_echo_and_pump_bypass']=m*(c['head_echo_segments']-1)*(c.get('head_echo_length_mm',.5)*.25+2*.35+.06)
    from serial_layout import balanced_issues
    area=sum(led.values());intervals,starts=balanced_issues(2*m+2,half,pack);issue=sum(intervals)/len(intervals);tops=2*n*n/issue
    return dict(N_real=n,N_complex_teeth=m*k,site_area_mm2=area,ledger=led,layout_complete=False,programmable_DFG_guides=m,fixed_image_guides=m,SOAs=m,physical_AWGR_radices=base['radices'],
        issue_ps=issue,issue_pattern_ps=intervals,calendar_starts=starts,time_pack=pack,useful_real_TOPS=tops,TOPS_mm2=tops/area,real_MACs_per_programmable_guide_traversal=n*n/(2*m*m),matrix_guide_visits=2*m*m,
        fixed_head_visits=m,signal_lap_ps=lap,idler_lap_ps=half,source_pump_span_GHz=((3 if c.get('separate_color_time') else 2)*((m-1)*c['stride']+k-1)+(c['image_gap_bins'] if c.get('separate_color_time') else 0)+2*c.get('cg_extra_bins',0))*c['pitch'],
        pump_facets=4*m,strict_gate_guard_ps=half-T,extra_time_mux_gates=m,signal_image_spatial_separation='orthogonal mode or polarization with a paid converter and timed active merge')
