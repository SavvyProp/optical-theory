"""Interleave independent columns inside each traveling-wave loop at 1 Gvector/s."""
import json,math
from math import sqrt,pi,gcd
import numpy as np
from ordinary_diagonals import layout
from nonlinear_compiler import iterate
from packed_lanes import tap_guard
from serial_terminal import design
from inverse_program import PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,COUPLING,SOA,relative,sampled_noise
from grouped_circular_stress import to_time,depleted
from resident_pump_energy import evaluate,MVMCall,PumpRead,ReturnPath

def calendar(h,packet,settle,period=1000.,min_rtt=320.,ng=2.2,db_cm=.1,slots=192):
    p=max(1,math.ceil(h*min_rtt/period))
    while gcd(p,h)>1:p+=1
    tr=p*period/h;ev=sorted((j*period+m*tr,j,m) for j in range(slots) for m in range(h))
    delta=np.diff([t for t,_,_ in ev]);phase=np.mod(np.arange(h)*tr,period)
    np.testing.assert_allclose(np.diff(np.r_[sorted(phase),period]),period/h,atol=1e-9)
    assert min(delta)>0 and abs(min(delta)-period/h)<1e-7
    return dict(depth=h,pipeline_periods=p,roundtrip_ps=tr,arrival_separation_ps=float(min(delta)),guarded_packet_ps=packet,gate_settling_ps=settle,
                net_slack_ps=float(min(delta)-packet-settle),event_count=len(ev),last_to_next_add_coincident_after_periods=p,
                visit_phases_ps=phase.tolist(),extra_propagation_cm=(tr-min_rtt)*.0299792458/ng,extra_db_per_trip=(tr-min_rtt)*.0299792458/ng*db_cm,
                delay_ps=(h*tr),installed_traveling_guides=1)
def clearance_calendar(h,packet,settle,period=1000.,min_rtt=320.,ng=2.2,db_cm=.1):
    # Unused temporal phases perform another drop of any previous-column residue.
    viable=[]
    for q in range(h+1,math.floor(period/(packet+settle))+1):
        for p in range(math.ceil(q*min_rtt/period),q+1):
            if gcd(p,q)==1:viable.append((p*period/q,q,p));break
    if not viable:raise ValueError('No separated active plus clearing grid')
    tr,q,p=min(viable)
    all_events=sorted(j*period+m*tr for j in range(192) for m in range(q))
    tight=float(min(np.diff(all_events)))
    np.testing.assert_allclose(tight,period/q,rtol=1e-9)
    return dict(depth=h,grid_slots=q,clearing_slots=q-h,pipeline_periods=p,roundtrip_ps=tr,arrival_separation_ps=tight,
                guarded_packet_ps=packet,gate_settling_ps=settle,net_slack_ps=tight-packet-settle,event_count=len(all_events),
                visit_phases_ps=np.mod(np.arange(h)*tr,period).tolist(),extra_propagation_cm=(tr-min_rtt)*.0299792458/ng,
                extra_db_per_trip=(tr-min_rtt)*.0299792458/ng*db_cm,delay_ps=(h-1)*tr,installed_traveling_guides=1)
def model(n,k,l,tm,db,br,seed,db_cm,settle,er,extra_gate,cal=True,cols=34,up=20,edge=1.5,routing='one_coupler',slope=4.,eta=.65,profile='dense'):
    h=math.ceil(n/(k*l));assert n%(k*l)==0
    single=routing=='one_coupler';planner=calendar if single else clearance_calendar
    s=planner(h,40*(1+(h-1)/n),settle,db_cm=db_cm);t=planner(l*tm,40.,settle,db_cm=db_cm)
    ds=s['extra_db_per_trip'];dt=t['extra_db_per_trip'];p,q=s['pipeline_periods'],t['pipeline_periods']
    epsilon=0. if er>200 else 10**(-er/20);th=sqrt(1-epsilon*epsilon)*10**(-extra_gate/20)
    leak=epsilon*10**(-extra_gate/20)
    ga=10**(db/10);sl=slope;g=ga
    u,c=design(l,eta,tm,.25+dt,.08+dt,.25+dt,.3+dt,groups=l)
    tr=c.sum()/sqrt(l);fixed=sum(u*u)/(.008*slope)
    # Each core and terminal employs a physical synchronized add/drop coupler.
    # The final full trip arrives at the next add time. Optical input, ring bar,
    # and release use the measured through amplitude.
    ideal_s=(th**(h+1))*10**(-(.5+ds)/20)
    ideal_t=(th**(l*tm+1))*10**(-(.25+dt)/20)
    if not single:
        ideal_s=th**(2*h);ideal_t=th**(2*l*tm)
    gfit=g*tr**2*ideal_t**2*ideal_s**2
    def prepare(w):
        pairs=layout(w,k,l,gfit,sl);out=[]
        for seq,ends in pairs:out.append((seq*10**(ds*(h-1)/20),ends))
        return out
    def forward(prog,x,mode,leaking):
        ns=n*up;ng=(h-1)*up;raw=tap_guard(to_time(x,ns)*sqrt(br/k),h-1,up,edge,0.,.3)
        ncol=len(raw);res=np.zeros((ncol,l,n),complex);energy=0.
        for seq,ends in prog:
            tones=[]
            for f in seq:
                pulse=to_time(f,ns);pulse=np.r_[pulse,pulse[:ng]];tones.append(pulse)
                energy+=np.sum(abs(pulse)**2)*PUMP_PHOTON_FJ/1000/ns
            memd=np.zeros((p,ns+ng),complex);memc=np.zeros_like(memd)
            for start in range(0,ncol,p if leaking else ncol):
                stop=min(start+(p if leaking else ncol),ncol);nn=stop-start
                d=th*raw[start:stop].copy();c=np.zeros_like(d)
                if leaking:d+=leak*memd[:nn];c+=leak*memc[:nn]
                for j,f in enumerate(tones):
                    if mode=='rotation':
                        a=COUPLING*sqrt(sl)*abs(f);z=COUPLING*sqrt(sl)*f*np.sinc(a/pi)
                        d,c=np.cos(a)*d-z.conj()*c,z*d+np.cos(a)*c
                    else:d,c=depleted(d,f,c,sl,12)
                    if j+1<h:
                        gate=th if single else th*th
                        d*=gate*10**(-(.4+ds)/20);c=np.pad(c[:,up:],((0,0),(0,up)))*gate*10**(-(.5+ds)/20)
                # The extra trip is a full-frame pickup line at the data delay.
                # Its idler phase reference is compensated once at extraction.
                if single:
                    d*=10**(-(.4+ds)/20);c*=10**(-(.5+ds)/20)
                    if leaking:memd[:nn]=d;memc[:nn]=c
                elif leaking:
                    # After last cross, recirculating field is e times the guide
                    # exit. All vacant slots are programmed to dump, requiring
                    # one further extinction factor per vacant arrival.
                    vacant=s['clearing_slots'];hops=vacant+1
                    memd[:nn]=d*leak**hops*th**vacant*10**(-(.4+ds)*hops/20)
                    memc[:nn]=c*leak**hops*th**vacant*10**(-(.5+ds)*hops/20)
                spec=np.fft.fft(th*c[:,:ns],axis=1)/ns
                for a,end in enumerate(ends):
                    ix=3*a*n+n-1+np.arange(n)
                    res[start:stop,a]+=spec[:,ix]*np.exp(-2j*pi*ix*end/n)/sqrt(k)
        # One native DFG accumulator. Only the native stored field can leak
        # forward after extraction; separate ideal raw-band releases set current.
        term=np.zeros_like(x,dtype=complex);mem=np.zeros((q,n),complex)
        for start in range(0,ncol,q if leaking else ncol):
            stop=min(start+(q if leaking else ncol),ncol);nn=stop-start
            acc=leak*mem[:nn].copy() if leaking else np.zeros((nn,n),complex)
            for a in range(l):
                step=th if single else th*th
                cur=res[start:stop,a]*10**(-(.08+dt)*a/20)*th*step**(a*tm)
                for j in range(tm):
                    theta=u[a]*10**(-(.3+dt)*j/20);cs=np.cos(theta);sn=np.sin(theta)
                    acc,cur=cs*acc+sn*cur,cs*cur-sn*acc
                    if j+1<tm:acc*=10**(-(.25+dt)/20)*step;cur*=10**(-(.25+dt)/20)*step
                if a+1<l:acc*=10**(-(.25+dt)/20)*step
            if single:
                acc*=10**(-(.25+dt)/20)
                if leaking:mem[:nn]=acc
            elif leaking:
                vacant=t['clearing_slots'];hops=vacant+1
                mem[:nn]=acc*leak**hops*th**vacant*10**(-(.25+dt)*hops/20)
            term[start:stop]=th*acc*sqrt(ga/br)
        return term,energy
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='correlated':
        ws=.3*ws+.7*ws[:,:1,:];ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='complex':
        ws=ws+1j*rng.normal(size=(2,n,n))/sqrt(n);ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    def fit(w):
        y,hst,_=iterate(w.astype(complex),w,lambda y:forward(prepare(y),np.eye(n),'rotation',False)[0].T,13,3)
        return prepare(y),min(hst)
    a,e=fit(ws[0]);b,e2=fit(ws[1]);x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));expect=x@ws[0].T@ws[1].T
    y,wp=forward(a,x,'depleted',True);z=forward(b,y,'depleted',True)[0]
    nr=np.random.default_rng(seed+542);sn=sqrt(PORT_PHOTONS/br)
    zn=forward(b,y+sampled_noise(nr,y.shape,ga)*sn,'depleted',True)[0]+sampled_noise(nr,y.shape,ga)*sn
    sig=n*br*PHOTON_PJ*(1-1/ga)/SOA
    def quote(ch):
        return evaluate((MVMCall(i,n*n,sig,(PumpRead('W',i if ch else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17)),
             {'W':ReturnPath(.8),'end':ReturnPath(.8+(.3+dt)*(tm-1))})['wall_fj_per_mac']
    return dict(n=n,k=k,l=l,db=db,brightness=br,seed=seed,tm=tm,routing=routing,slope=slope,eta=eta,profile=profile,propagation_db_cm=db_cm,settle_ps=settle,extinction_db=er,gate_insertion_db=extra_gate,
                core_calendar=s,terminal_calendar=t,scheduled=bool(min(s['net_slack_ps'],t['net_slack_ps'])>=0),basis=[e,e2],cols=cols,noisy_pair=relative(zn,expect),det_pair=relative(z,expect),
                fresh_W_fj=quote(1),same17_fj=quote(0),weight_optical_pj=wp,fixed_optical_pj=fixed,
                source_teeth=l*(2*n-1),source_span_thz=((3*l-1)*n-2)*.025,compute_visits=k*h,terminal_visits=l*tm,installed_guides=k+1,
                useful_gmac_s_per_guide_at_1g=n*n/(k+1),minimum_add_drop_switches_per_waveband=(1 if single else 2)*(k+1),
                assumptions='One switch each per data and idler unless broadband shared, one terminal native add/drop, sorted raw bands need independent gates, populated pulse train and phase locks. Extra release trip, delay loss and actual same-grid inter-column leftovers included. Alternate unused port receives vacuum. Fixed terminal pump assumed ideal undepleted; average returned W price, calibrated alternatives separate.')
if __name__=='__main__':
    for n,k,l in [(48,2,2),(64,4,1),(48,3,2),(64,2,1)]:
        for tm in [3,4,2]:
            for loss,er,gate in [(0.,300.,0.),(.03,40,.03),(.1,40,.05),(.1,30,.05),(.3,25,.1)]:
                print(json.dumps(model(n,k,l,tm,25,100000,101,loss,12.,er,gate),allow_nan=False),flush=True)
