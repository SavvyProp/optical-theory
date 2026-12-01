"""Counterpropagating bank blocks sharing one stationary nonlinear waveguide.

The logical optical directions carry independent pump masks, signal fields and
idler accumulators. Pairing them changes physical nonlinear/return area, while
keeping both native I/O banks and the full set of H^2 F^2 matrix coefficients.
"""
import math
import numpy as np
from bank_geometry import bundle_area,V_MM_PER_PS

def pairs(h,L):
    size=h*h*L;idx=np.arange(size)
    if h%2==0:
        bo,bi,a=np.unravel_index(idx,(h,h,L))
        perm=np.ravel_multi_index(((bo+h//2)%h,(bi+h//2)%h,a),(h,h,L))
    else:
        # For odd sizes leave the last occupied logical lane unpaired.
        perm=idx.copy();n=size//2;perm[:n]=idx[n:2*n];perm[n:2*n]=idx[:n]
    return [(int(i),int(perm[i])) for i in idx if i<perm[i]]

class CoupledDirections:
    def __init__(self,op,device):
        self.op=op;self.c=op.c;self.units=pairs(op.h,op.L);self.built=np.array(self.units)
        if not len(self.built):raise ValueError('Two or more independent occupied logical routes are needed for opposite propagation.')
        self.left,self.right=self.built.T;rg=np.random.default_rng(device+1119971);q=len(self.left)
        self.planes=[]
        # Center-aligned point defects plus a delayed off-center point defect.
        # Maximum differential time is user-exposed and must fit finite padding.
        for coef in range(2):
            H=[]
            for field in ('signal','idler','pump'):
                db=self.c.get('contra_'+field+'_reflection_db',self.c.get('contra_reflection_db',48.))
                amp=10**(-db/20)/np.sqrt(2);offset=rg.uniform(-1,1,q)*self.c.get('contra_delay_ps',8.) if coef else np.zeros(q)
                phase=rg.uniform(-np.pi,np.pi,q);mid=(op.f-1)*(1 if field=='pump' else .5)
                spec=1j*amp*np.exp(1j*phase[:,None]-2j*np.pi*offset[:,None]*op.c['pitch']/1000*(op.freq-mid))
                H.append((float(np.sqrt(1-amp**2)),spec,not np.any(offset)))
            self.planes.append(H)
    def face(self,number):
        # Labels follow a bouncing optical packet. The laboratory-frame
        # scatterers remain fixed while both pumps change direction each visit.
        l,r=self.built.T;self.left,self.right=(r,l) if number%2 else (l,r)
    def aperture(self,t,start,end,ids):
        # Integrate the local EO coupling along an optical ray as the RF
        # wave travels across the electrode. t has site as its trailing axis.
        from wrappers import rotation
        op=self.op;S=op.sites;norm=op.c['pitch']/1000;sm=np.full(S,op.c['contra_smear_ps'][0]);sm[self.right]=op.c['contra_smear_ps'][1]
        sm=sm[ids]*norm;m=op.c.get('contra_gate_margin_ps',0.)*norm;edge=op.c['edge_ps']*norm
        if op.c.get('contra_equalized_gate'):
            from dual_ended_gate import design
            co,back=op.c['contra_smear_ps'];width=(end-start)/norm
            grid,amp,_,_=design(round(width,7),float(co),float(back),float(op.c['contra_gate_margin_ps']),float(op.c['edge_ps']),float(op.c.get('physical_gate_bandwidth_GHz',100.)))
            data=np.interp((t-start)/norm,grid,amp,left=0.,right=0.)
            return np.broadcast_to(data,np.broadcast_shapes(data.shape,sm.shape))
        val=0.
        for z in (np.arange(15)+.5)/15-.5:
            val+=rotation(t-start+m+z*sm,edge)-rotation(t-end-m+z*sm,edge)
        return np.sin(val/15)
    def mixed(self,s,i,p,step=.5):
        strength=self.c.get('contra_mixed_nonlinear',0.)
        if not strength:return
        mode_ids=[self.left,self.right]
        sv=np.stack([s[:,v] for v in mode_ids]);iv=np.stack([i[:,v] for v in mode_ids]);pv=np.stack([p[:,v] for v in mode_ids])
        def gradients(S,I,P):
            ds=np.zeros_like(S);di=np.zeros_like(I);dp=np.zeros_like(P)
            for h in (0,1):
                for a in (0,1):
                    for b in (0,1):
                        if h==a==b:continue
                        # Complex phase may be chosen adversarially by the
                        # process. Conjugate reverse orientation is imposed.
                        phase=np.exp((1 if h==0 else -1)*1j*self.c.get('contra_mixed_phase',.37)*(1+(a!=h)+2*(b!=h)))
                        k=strength*phase;ds[a]+=k*P[h]*I[b].conj();di[b]+=k*P[h]*S[a].conj();dp[h]-=k.conjugate()*S[a]*I[b]
            return ds,di,dp
        d=gradients(sv,iv,pv);d=gradients(sv+.5*step*d[0],iv+.5*step*d[1],pv+.5*step*d[2])
        for n,j in enumerate(mode_ids):s[:,j]+=step*d[0][n];i[:,j]+=step*d[1][n];p[:,j]+=step*d[2][n]
    def synchronize(self,arr):
        # Reciprocity of the common ring group delays, allowing per-port drift
        # in the external detection and coupling fixtures.
        arr[self.right]=arr[self.left]
    def plane(self,s,i,p,n,rng=None):
        for x,(a,h,instant) in zip((s,i,p),self.planes[n]):
            H=h[None,:,:]
            if self.c.get('contra_reflection_phase_jitter',0.) and rng is not None:
                H=H*np.exp(1j*rng.normal(0,self.c['contra_reflection_phase_jitter'],(len(x),len(self.left),1)))
            y=x[:,self.left,:];z=x[:,self.right,:]
            if instant:
                t=H[:,:,:1];x[:,self.left,:]=a*y+t*z;x[:,self.right,:]=a*z-t.conj()*y
            else:
                # All-pass per-frequency reciprocal scattering between the two
                # directions. Two coupled physical directions conserve energy.
                Y=np.fft.fft(y,axis=-1);Z=np.fft.fft(z,axis=-1)
                x[:,self.left,:]=a*y+np.fft.ifft(H*Z,axis=-1);x[:,self.right,:]=a*z-np.fft.ifft(H.conj()*Y,axis=-1)

def area(base,fixture='independent-gates',retimer=True):
    gg=dict(base);h,L,F=gg['h'],gg['local_guides_per_bank_pair'],gg['comb_teeth_per_native_rail'];pairs_=pairs(h,L);S=h*h*L;B=S-len(pairs_)
    sg=dict(gg['sites']);scale=B/S
    for key in ('nonlinear_guides','pump_add_drop_structures','hybrid_two_mode_transitions','active_group_delay_reset_cells','return_shape_transitions','etch_level_transitions'):
        if key in sg:sg[key]*=scale
    path=gg.get('shared_return_path_mm',gg['physical_delay_mm_per_guide']);sg['common_delay_register']=bundle_area(path,B)
    if fixture=='reciprocal-shared-gate':sg['common_timed_exchange']*=scale
    elif fixture!='independent-gates':raise ValueError('Unknown counterpropagating access geometry.')
    # Two high-band access buses serve both senses. Opposite directions have
    # distinct external pump fields/landings and electronic timing paths.
    sg['counterprop_directional_port_corridors']=B*.18
    sg['counterprop_dereference_and_leak_monitors']=B*.07
    sg['extracted_branch_delay_trim']=sg.get('extracted_branch_delay_trim',S*.06 if retimer else 0.)
    area=sum(sg.values());tops=gg['useful_TOPS'];eff=gg['issue_ps'];lp=gg['complete_control_windows_per_vector']
    if fixture=='reciprocal-shared-gate':
        lp-=2*len(pairs_);loads=gg['fast_control_loads']-len(pairs_);on=gg['sum_gate_on_ps_per_vector']-2*len(pairs_)*gg['signal_window_ps']
    else:loads=gg['fast_control_loads'];on=gg['sum_gate_on_ps_per_vector']
    return dict(gg,sites=sg,area_mm2=area,intrinsic_TOPS_per_mm2=tops/area,installed_TOPS_50=math.floor(50/area)*tops,installed_TOPS_100=math.floor(100/area)*tops,
        directional_fixture=fixture,high_spatial_tooth_slots_per_paired_physical_guide=2*gg['grid_teeth'],
        peak_distinct_high_frequencies_per_physical_guide=gg['grid_teeth'],independently_programmed_logical_paths=S,physical_guides=B,dual_mode_registers=B,paired_directions=len(pairs_),
        logical_pairs=pairs_,directional_register_states=2*S,MAC_per_guide_transit=gg['n']**2/(B*gg['visits_per_guide']),
        total_guide_transits=B*gg['visits_per_guide'],total_directional_interactions=S*gg['visits_per_guide'],total_pump_masks_per_vector=S*gg['visits_per_guide'],
        dark_clear_visits=B,physical_ppln_pieces=(gg.get('physical_ppln_pieces',S)*B//S),
        fast_control_loads=loads,complete_control_windows_per_vector=lp,edges_per_vector=2*lp,sum_gate_on_ps_per_vector=on,
        added_fj_per_MAC_0p1_pJ_pulse=100*lp/gg['n']**2,added_fj_per_MAC_1V_50ohm=1000*on/(50*gg['n']**2))

def physical_timing(gg,fixture,ng=2.2,rf_ng=2.25,bandwidth=100.):
    """Guard for optical/RF transit time and both counterpropagating registers."""
    local=gg['gate_length_mm'];co=abs(ng-rf_ng)*local/.299792458;back=(ng+rf_ng)*local/.299792458
    slot=gg['core_slot_ps'];clock=gg['clock_ps'];walk=gg['local_relative_walk_ps']
    min1=min(gg['minimum_signal_guard_ps'],gg['minimum_idler_guard_ps']);req=gg['required_transition_and_jitter_guard_ps']
    if fixture=='synchronous-equalized':
        from dual_ended_gate import qualify
        if min1<req:return dict(ok=False)
        c=qualify(gg['signal_window_ps'],co,back,min1,bandwidth=bandwidth)
        if c is None:return dict(ok=False)
        return dict(ok=True,remaining_guide_guard_ps=min1,per_direction_transit_smear_ps=[co,back],aperture_expansion_ps=2*c['margin_ps'],
                    opposing_launch_offset_ps=0.,fixture=fixture,required_guard_ps=req,equalized_drive=c)
    elif fixture=='synchronous-traveling':adj=back;extra=back;smears=[co,back]
    elif fixture=='synchronous-lumped':adj=ng*local/.299792458;extra=adj;smears=[adj,adj]
    elif fixture=='staggered-two-gates':
        # Opposite directions use independently oriented neighboring add/drop
        # fixtures. Verify all shifted opposite-going stored-slot widths.
        T=1000/gg['pitch_GHz'];h=gg['visits_per_guide'];n=gg['streams'];C=h+1;period=C*clock
        offsets=[j*C*slot for j in range(n)];D=slot/2
        timed=[]
        for t0 in offsets:
            for v in range(C):
                off=min(v,h)*walk;timed.append(((t0+v*clock+off)%period,gg['signal_window_ps'],'A'))
                timed.append(((t0+v*clock+D+off)%period,gg['signal_window_ps'],'B'))
        timed.sort();adj=min((timed[(i+1)%len(timed)][0]+(period if i+1==len(timed) else 0))-t-w for i,(t,w,_) in enumerate(timed))
        return dict(ok=adj>=req-1e-9,remaining_guide_guard_ps=adj,per_direction_transit_smear_ps=[co,co],
                  aperture_expansion_ps=co,opposing_launch_offset_ps=D,fixture=fixture,required_guard_ps=req)
    else:raise ValueError('Select a physical bidirectional coupling fixture.')
    return dict(ok=min1-adj>=req-1e-9,remaining_guide_guard_ps=min1-adj,
                per_direction_transit_smear_ps=smears,aperture_expansion_ps=extra,opposing_launch_offset_ps=0.,fixture=fixture,required_guard_ps=req)

def timed_setup(dim,profile,opts,fixture='synchronous-traveling',clocks=(120.,140.,160.,180.,200.,220.,240.,280.,320.),gate=1.9):
    from stationary_run import setup
    cands=[]
    for clock in clocks:
        for k in range(1,9):
            try:c,g=setup(*dim,profile,clock=clock,gate=gate,streams=k,opts=opts)
            except ValueError:continue
            time=physical_timing(g,fixture,bandwidth=opts.get('physical_gate_bandwidth_GHz',100.))
            if not time['ok']:continue
            side='independent-gates' if fixture=='staggered-two-gates' else 'reciprocal-shared-gate'
            g=area(g,side,c.get('retime_extracted_guides',False));g['timing_fixture']=time;g['physical_clock_and_flight_verified']=True
            B=g['physical_guides'] if side=='reciprocal-shared-gate' else g['independently_programmed_logical_paths']
            g['sum_gate_on_ps_per_vector']+=2*B*time['aperture_expansion_ps']
            g['added_fj_per_MAC_1V_50ohm']=1000*g['sum_gate_on_ps_per_vector']/(50*g['n']**2)
            c.update(physical_duplex_aperture=True,contra_smear_ps=time['per_direction_transit_smear_ps'],contra_gate_margin_ps=.5*time['aperture_expansion_ps'])
            if fixture=='synchronous-equalized':
                d=time['equalized_drive'];c['contra_equalized_gate']=True
                g['sites']['second_RF_pad_and_clock_fanout']=B*.065;g['area_mm2']=sum(g['sites'].values());g['fast_control_loads']+=B
                g['physical_RF_ports']=g['fast_control_loads'];g['complete_control_windows_per_vector']+=2*B;g['edges_per_vector']=2*g['complete_control_windows_per_vector']
                g['sum_gate_on_ps_per_vector']=2*B*d['total_two_terminated_normalized_V2_ps']+2*g['h']*1000/g['pitch_GHz']
                g['added_fj_per_MAC_1V_50ohm']=1000*g['sum_gate_on_ps_per_vector']/(50*g['n']**2);g['added_fj_per_MAC_0p1_pJ_pulse']=100*g['complete_control_windows_per_vector']/g['n']**2
                g['intrinsic_TOPS_per_mm2']=g['useful_TOPS']/g['area_mm2'];g['installed_TOPS_50']=math.floor(50/g['area_mm2'])*g['useful_TOPS'];g['installed_TOPS_100']=math.floor(100/g['area_mm2'])*g['useful_TOPS']
            cands.append((g['intrinsic_TOPS_per_mm2'],c,g))
    if not cands:raise ValueError('No guarded bidirectional register schedule at the supplied clock and electrode length.')
    return max(cands,key=lambda item:item[0])[1:]
