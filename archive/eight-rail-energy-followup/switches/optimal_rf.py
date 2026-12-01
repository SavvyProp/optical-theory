"""Bounded piecewise-linear RF drive optimized for extinction throughout two plateaus."""
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog

@lru_cache(maxsize=512)
def pulse(q,k,width):
    dt=.125; ns=2048; t=(np.arange(ns)-ns/2)*dt
    f=np.fft.rfftfreq(ns,dt); ghz=f*1000.
    loss=(q.skin*(1+1j)*np.sqrt(ghz)+q.dielectric*ghz)*np.log(10)/200.
    source=1/(1+1j*ghz/q.bw)
    z=(np.arange(32)+.5)*q.length/32
    h=[]
    for j in range(k):
        dist=j*(q.length+q.pitch_extra)+z
        prop=np.exp(-loss[:,None]*dist-2j*np.pi*f[:,None]*(q.nrf-q.nopt)*(z-q.length/2)/.299792458)
        h.append(source*q.length/q.vpi_length*prop.mean(axis=1))
    h=np.array(h)
    # One feed-forward pattern per load/release window class; voltage is
    # identically zero outside the two commanded transitions.
    guard=12.; edge=width/2
    knots=np.unique(np.r_[np.arange(-edge-guard,-edge+guard,1.),np.linspace(-edge+guard,edge-guard,6),np.arange(edge-guard,edge+guard+1,1.)])
    eye=np.eye(len(knots))
    basis=np.asarray([np.interp(t,knots,y,left=0,right=0) for y in eye[1:-1]])
    spec=np.fft.rfft(basis)
    bank=np.fft.irfft(h[:,None,:]*spec,n=ns)
    active=((t>=-edge+4.6)&(t<=edge-4.6))
    quiet=(abs(t)>=edge+4.6)
    keep=(active|quiet)&((np.arange(ns)%4)==0)
    H=bank[:,:,keep].transpose(0,2,1).reshape(-1,len(basis))
    target=np.tile(active[keep].astype(float),k)
    compressed=None
    for high,low in ((.046,.033),(.055,.022),(.038,.047)):
        tol=np.where(target>.5,high,low)
        # Linear program minimizes integrated unsigned source voltage.
        n=len(basis); zeros=np.zeros_like(H); I=np.eye(n); costs=np.sum(basis,axis=1)*dt
        A=np.block([[H,zeros],[-H,zeros],[I,-I],[-I,-I]])
        b=np.r_[target+tol,-target+tol,np.zeros(2*n)]
        LP=linprog(np.r_[np.zeros(n),costs],A_ub=A,b_ub=b,bounds=[(-q.vlimit,q.vlimit)]*n+[(0,q.vlimit)]*n,method='highs')
        if not LP.success:continue
        drive=LP.x[:n]@basis
        wave=np.fft.irfft(h*np.fft.rfft(drive),n=ns)
        # Center using the archived convention. Require fully settled ports
        # within the originally imposed temporal window.
        out=[];left=t<0
        for s in wave:
            def cross(x):
                hits=np.flatnonzero((s[:-1]<x)&(s[1:]>=x)&left[:-1])
                if len(hits)==0:return None
                i=min(hits,key=lambda ix:abs(t[ix]+width/2))
                return t[i]+dt*(x-s[i])/(s[i+1]-s[i])
            lo,hi,mid=cross(.1),cross(.9),cross(.5)
            if None in (lo,hi,mid):break
            out.append((s,hi-lo,mid+width/2))
        if len(out)!=k:continue
        centers=[r[2]for r in out];delay=np.mean(centers)
        d=np.abs(t-delay);inside=d<(edge-5.);outside=(d>edge+5.)&(d<edge+28.)
        power=[np.sin(np.pi*s*.5)**2 for s,_,_ in out]
        cross_loss=max(np.max(1-p[inside]) for p in power)
        off_leak=max(np.max(p[outside]) for p in power)
        row=dict(wall_pj=float(np.sum(drive**2)*dt/50/q.efficiency),peak_v=float(np.max(abs(drive))),
                 edge_10_90_ps=float(max(r[1] for r in out)),rf_center_spread_ps=float(np.ptp(centers)),
                 equivalent_full_ramp_ps=float(max(r[1] for r in out)/.8+np.ptp(centers)),
                 worst_cross_leak_power=float(cross_loss),worst_bar_leak_power=float(off_leak),
                 source_terms=k,dc_vpi=q.vpi_length/q.length)
        if cross_loss+off_leak>.01:continue
        if compressed is None or compressed['wall_pj']>row['wall_pj']:compressed=row
    return compressed
