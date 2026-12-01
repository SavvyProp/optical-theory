"""Constructively compile arbitrary W into parallel adjacent rotations in one SFG guide."""
import json
from datetime import datetime,timezone
import numpy as np
from coherent_bands import OUT,dense,indices,relative
from subvisits import HNU_DATA,HNU_IDLER
from flat_swap import couple

def qr_layers(A):
    n=len(A); a=A.copy(); layers=[]
    for t in range(2*n-3):
        rot=[]
        for j in range(n-1):
            i=n-1+2*j-t
            if not j<i<n:continue
            x,y=a[i-1,j],a[i,j]
            if abs(x)+abs(y)<1e-14:continue
            angle=np.arctan2(-y*(1 if x>=0 else -1),abs(x))
            c,s=np.cos(angle),np.sin(angle)
            top=a[i-1].copy();bot=a[i].copy()
            a[i-1]=c*top-s*bot;a[i]=s*top+c*bot
            rot.append((i-1,angle))
        layers.append(rot)
    d=np.sign(np.diag(a))
    np.testing.assert_allclose(a,np.diag(d),atol=2e-12)
    return layers,d

def compile(w):
    n=len(w);U,sv,Vt=np.linalg.svd(w);s=max(1.,1.02*sv[0])
    left,dl=qr_layers(U);right,dr=qr_layers(Vt.T)
    def taps(rot,sign):
        h=np.zeros(2*n-1)
        for i,angle in rot:h[2*i+1]=angle*sign*(-1)**i
        return h
    out=[('odd',taps(rot,1)) for rot in right]
    diag=np.zeros(2*n-1);diag[::2]=np.arccos(np.clip(dl*dr*sv/s,-1.,1.))
    out.append(('even',diag));out.extend(('odd',taps(rot,-1)) for rot in reversed(left))
    return out,s

def mask(n,case,leak):
    d=np.abs(np.subtract.outer(np.arange(n),np.arange(n)))
    target=(d==1) if case=='odd' else (d==0)
    return np.where(target,1.,leak/np.maximum(1,d)**1.5)

def native(program,s,bits=0,leak=0.,amp=0.):
    n=len(program[0][1])//2+1
    lev=max(max(abs(h)) for _,h in program)/(2**(bits-1)-1) if bits else 0.
    even=np.arange(n)%2==0;eye=np.eye(n)
    q=eye*even[:,None];a=eye*(~even)[:,None];load=0.
    for band,h in program:
        if lev:h=np.rint(h/lev)*lev
        if leak:
            H=(1+amp)*h[indices(n)]*mask(n,band,leak)
            q,a=couple(q,a,H)
        elif band=='even':
            th=(1+amp)*h[::2,None];c=np.cos(th);sn=np.sin(th)
            q,a=c*q-sn*a,sn*q+c*a
        else:
            sites=np.flatnonzero(abs(h[1::2])>1e-14)
            upper=sites+1
            qi=np.where(sites%2==0,sites,upper);ai=np.where(sites%2==0,upper,sites)
            th=(1+amp)*h[2*sites+1,None];c=np.cos(th);sn=np.sin(th)
            q[qi],a[ai]=c*q[qi]-sn*a[ai],sn*q[qi]+c*a[ai]
        load+=60000*np.sum(abs(q)**2*HNU_DATA+abs(a)**2*HNU_IDLER)*(1-10**(-.5/10))/.121/n**2
        if band=='even':q*=even[:,None];a*=(~even)[:,None]
    return (q+a)*s,load

def test():
    rows=[]
    for n in (4,8,16,32,48,64,96,128):
        ws=dense(n,261126)
        compiled=[compile(w) for w in ws]
        programs,s=compiled[0];E=1000*sum(np.sum(h*h) for _,h in programs)/(.032*.25*n*n)
        guide_visits=len(programs)
        nominal=[native(p,s0) for p,s0 in compiled]
        np.testing.assert_allclose(nominal[0][0],ws[0],atol=8e-12)
        np.testing.assert_allclose(nominal[1][0]@nominal[0][0],ws[1]@ws[0],atol=1e-11)
        stress={}
        # Matched accuracy can be verified at every width. Full eight stress
        # cases at small-to-mid width keep runtime bounded.
        cases=[('ideal',0,0.,0.),('9bit',9,0.,0.),('tap_leak_0.03',0,.03,0.)]
        if n<=64:cases.extend([('8bit',8,0.,0.),('tap_leak_0.1',0,.1,0.),('area_1pct',0,0.,.01),('combined',9,.03,.005)])
        for label,b,l,off in cases:
            A=native(*compiled[0],b,l,off)[0];B=native(*compiled[1],b,l,off)[0]
            stress[label]=dict(single=relative(A,ws[0]),pair=relative(B@A,ws[1]@ws[0]))
        terminal=60000*HNU_DATA*(1-1/s**2)/(.121*n)
        fixed2=2*1000*(np.pi/2)**2/(.032*.25*n*n)
        rows.append(dict(width=n,unitary_rotation_layers=4*n-6,main_visits=guide_visits,visits_with_fixed_ports=guide_visits+2,
                         source_union_pump_teeth=2*n-1,source_pump_span_thz=(2*n-2)*.025,
                         maximum_simultaneously_loaded_weights=int(max(np.count_nonzero(h) for _,h in programs)),
                         useful_macs_per_main_visit=n*n/guide_visits,noninterleaved_main_guides_1gvec_s=int(np.ceil(.32*guide_visits)),
                         fresh_main_pump_fj_mac=E,inline_gain=nominal[0][1],terminal=terminal,two_cold_boundary_pumps=fixed2,
                         conditional_cold_partial=E+nominal[0][1]+terminal+fixed2,
                         conditional_17col_adjacent_lower_scenario=E*(1+16*(1-.99*10**(-.8/10)))/17+nominal[0][1]+terminal+fixed2*(1-.99*10**(-.8/10)),stress=stress))
        print(n,flush=True)
    datum=dict(sequence=30,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='005/015/027',
       name="Exact parallel Givens compiler on parity-interleaved data/idler modes of one spectrally selective SFG waveguide",
       construction="Move only odd indexed native teeth to reversed-order idler coordinates; even teeth remain on the native band. Program a one-guide interaction H[i,j]=h[i+j]g[i−j]. An odd-sum pump with matched differences +1 and −1 gives precisely one adjacent rotation on the occupied parity subspace; up to floor(N/2) distinct adjacent rotations share the guide and traversal. Even-sum pumps with only difference 0 drive N independent native/empty-partner rotations; discard the empty-partner subspace once to implement any signed singular attenuation cos(theta_j). For W=U Sigma Vᵀ, eliminate V and U by an explicit adjacent-row QR wavefront t=2j+N−1−i; each layer acts on disjoint pairs. Execute V layers forward, one signed singular layer, and inverse U layers in reverse order. This constructs an exact compiler at EVERY width in 4N−5 main traversals using at most 2N−1 addressable pumps. Optical ports accept complex x directly and return the full signed-real W x in original tooth order; active weight programs remain optical combs.",
       hypothesis="Shape longitudinal phase matching as a function of difference index so programmable anti-diagonal taps become many independent Givens rotations. Generic arbitrary-W compilation then has exact size and depth guarantees with no numerical inverse-design requirement.",
       falsifier="All-basis verify two independently supplied dense matrices and their true product through N=128. Sweep tap bit depth, common area errors and nonzero difference sidelobes using the full two-color Hamiltonian and parity selection. g is a physical filter-shaped coupling, not a software address mask; a subsequent wave-propagation test must establish it. For low-gain idealization choose pump group delay midway between data and idler so phase mismatch ∝ i−j; a longitudinal grating with a DC plus first Fourier harmonic selects differences 0,±1 on a discrete comb grid. Strong multi-line coupling and walkoff can alter this spectrum.",
       assumptions="0.5dB inline loss, 12.1% gain in both colors, .032/pJ at 25% source for the desired coupling, conservative two full cold fixed-tone SFG boundary raises for odd-tooth parity encoding/decoding. One programmable nonlinear guide plus one shared parity boundary converter, static spectral reversal/interleavers, middle discarded parity filter, two color loops. Calibrated per-visit gain, coherent envelopes, shaped grating efficiency, temporal walkoff, finite loaded pump, uncontrolled cascaded conversion and ASE/saturation unqualified here. Parallel adjacent rotations are mathematically the same kind of Givens operation used in existing interferometers; this proposal implements multiple independently pumped rotations per transit of one nonlinear guide. Fresh-vs-17 cost retains every changing-W mask cold; conditional reuse demands per-mask coherent return bank.",rows=rows)
    (OUT/'proposal-030.json').write_text(json.dumps(datum,indent=2)+'\n')
if __name__=='__main__':test()
