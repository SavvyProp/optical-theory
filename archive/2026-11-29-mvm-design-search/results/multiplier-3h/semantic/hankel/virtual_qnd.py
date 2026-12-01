"""Mirror-detuned cascaded quadratic Raman cells cancel the unwanted diagonal Kerr terms in a folded QND."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy import fft
from reflectors import OUT,dense,relative
from hankel_qnd import programs
from recompiled_qnd import order
from folded_qnd import grid
from subvisits import HNU_DATA

def runstage(w,x,pitch,bright,rf,cycles,strength,paired,mismatch,material,steps_factor):
    n=len(w);m=1<<(n-1).bit_length();N=1<<(4*n-1).bit_length();guard=n//8;ind=(np.arange(n)-n//2)%N;ip=(np.arange(2*n-1)-(n-1))%N;mask=np.zeros(N,bool);mask[(np.arange(-guard,n+guard)-n//2)%N]=True
    z=np.exp(2j*np.pi*(n-1-2*(n//2))*np.arange(N)/N);delta=cycles*2*np.pi;g=np.sqrt(.032*pitch/25*strength);keff=(2 if paired else 1)*g*g/delta
    _,H,D=programs(w,9);K=2*H;seq=order(n,'gray',0);loss=10**(-.5/10);RT=.99*10**(-.8/10);rvar=(1+(m-1)*(1-RT))*2/.4
    ER=rf*np.sqrt((np.sum(K*K)/(2*keff**2*.25))/rvar);R0=np.sqrt(ER);Bpj=60000*HNU_DATA*1e-3;scale=np.sqrt(Bpj*bright)
    qf=np.zeros((len(x),N),complex);qf[:,ind]=scale*x[:,::-1]/np.sqrt(2);vf=np.zeros_like(qf);vf[:,ind]=scale*x/np.sqrt(2);bf=np.zeros_like(qf);R=np.full(len(x),R0,complex);S=R.copy()
    Pwall=base=amp=harm=0.;invar=leak=0.;peak=0.;broad=0.
    def tf(v):return fft.ifft(v,axis=1)*N
    def fr(v):return fft.fft(v,axis=1)/N
    for m1,i in enumerate(seq):
        nom=K[i]/(np.sqrt(2)*keff*R0);Pwall+=nom@nom;pf=np.zeros_like(qf);pf[:,ip]=nom
        base+=2*ER if m1==0 else np.mean(np.maximum(ER-RT*abs(R)**2,0)+np.maximum(ER-RT*abs(S)**2,0))
        R=R0*np.exp(1j*np.angle(R));S=R0*np.exp(1j*np.angle(S));qf[:,ind]*=D[i][::-1];vf[:,ind]*=D[i]
        dat=np.stack((tf(qf),tf(vf),tf(bf),tf(pf),np.broadcast_to(R[:,None],qf.shape),np.broadcast_to(S[:,None],qf.shape),np.zeros_like(qf),np.zeros_like(qf),np.zeros_like(qf),np.zeros_like(qf)))
        phase=np.exp(-.5j*delta/round(steps_factor*cycles));ds=1/round(steps_factor*cycles)
        def number(y):return ((abs(y[:6])**2).sum(0)+2*(abs(y[6:])**2).sum(0)).mean(1)
        def deriv(st):
            q,v,b,p,r,s,ap,an,hp,hn=st
            neg=1. if paired else 0.;mb=ap+neg*an;mh=hp+neg*hn;nb=ap-neg*(1+mismatch)*an;nh=hp-neg*(1+mismatch)*hn
            C=q*p;DL=b*r;A=p*s*z;DH=v*b
            out=np.stack((-1j*g*p.conj()*mb,-g*b.conj()*nh,-g*(r.conj()*nb+v.conj()*nh),-1j*g*(q.conj()*mb+s.conj()*z.conj()*mh),
                    -g*b.conj()*nb,-1j*g*p.conj()*z.conj()*mh,-1j*g*(C+1j*DL),-1j*neg*g*(C-1j*(1+mismatch)*DL),
                    -1j*g*(A+1j*DH),-1j*neg*g*(A-1j*(1+mismatch)*DH)))
            if material:
                inten=abs(st[:6])**2;mu=2*inten.sum(0)-inten
                # Known global mean due to both flat auxiliary reference waves
                # can be compensated by static guide phase; data phase cannot.
                bias=4*ER*np.ones((6,1,1));bias[4:]-=ER
                out[:6]+=1j*material*keff*(mu-bias)*st[:6]
            return out
        begin=number(dat);he=0.
        for _ in range(round(steps_factor*cycles)):
            dat[[6,8]]*=phase;dat[[7,9]]*=phase.conjugate()
            a=deriv(dat);b=deriv(dat+ds*a/2);c=deriv(dat+ds*b/2);e=deriv(dat+ds*c);dat+=ds*(a+2*b+2*c+e)/6
            dat[[6,8]]*=phase;dat[[7,9]]*=phase.conjugate()
            frac=2*(abs(dat[6:])**2).sum(0).mean(1)/begin;peak=max(peak,float(max(frac)));he+=np.mean(2*(abs(dat[6:])**2).sum(0))*ds
        after=number(dat);invar=max(invar,float(np.max(abs(after-begin)/begin)));discard=np.mean(2*(abs(dat[6:])**2).sum(0));harm+=discard
        leak=max(leak,float(np.max(2*(abs(dat[6:])**2).sum(0).mean(1)/begin)))
        qf,vf,bf,pf,rr,ss=[fr(d) for d in dat[:6]];qf[:,ind]*=D[i][::-1];vf[:,ind]*=D[i]
        amp+=1000*(1-loss)/.121/n**2*(np.mean(np.sum(abs(qf)**2+abs(vf)**2+abs(bf)**2,axis=1))+he)
        qf[:,~mask]=0;vf[:,~mask]=0;bf[:,~mask]=0;R=rr[:,0];S=ss[:,0]
    Y=bf[:,ind]/scale;term=np.mean(np.sum(abs(Y)**2,axis=1))*60000*HNU_DATA*(1-bright)/(.121*n*n)
    return Y,dict(program_pump=1000*Pwall/(.25*n*n),fixed_ref_pump=1000*base/(.4*n*n),all_rail_gain=amp,term=term,
        scoped_fj_mac=1000*(Pwall/.25+base/.4)/n**2+amp+term,effective_fwm_inverse_pj=keff,average_virtual_dump_pj_per_slot=harm/m,
        peak_virtual_fraction=peak,worst_end_virtual_fraction=leak,worst_photon_invariant_error=invar)

def main():
    rows=[]
    for n in (8,16,32,64):
        ws=dense(n,261126);rg=np.random.default_rng(8895+n);x=rg.uniform(-np.sqrt(3),np.sqrt(3),(3,n));tar=x@ws[0].T@ws[1].T
        for C,E,pr,mis,sl in [(1,1,False,0,0),(1,1,True,0,0),(2,1,True,0,0),(1,4,True,.003,0),(2,4,True,.003,.01),(2,16,True,.003,.05)]:
            A,L=runstage(ws[0],x,25.,.2,.35,C,E,pr,mis,sl,32);B,M=runstage(ws[1],A,25.,.2,.35,C,E,pr,mis,sl,32)
            if n<=16:
                Z,_=runstage(ws[0],x[:1],25.,.2,.35,C,E,pr,mis,sl,64);refine=relative(A[:1],Z)
            else:refine=None
            rows.append(dict(width=n,grid=grid(n,25.),detune_cycles=C,quadratic_slope_factor=E,paired_opposite_detuning=pr,negative_path_mismatch=mis,remaining_material_kerr_over_effective=sl,
                  finite_pair=relative(B,tar),rms_imag=np.linalg.norm(B.imag)/np.linalg.norm(tar),stages=[L,M],higher_step_error=refine,
                  electrical_fj_mac=(L['scoped_fj_mac']+M['scoped_fj_mac'])/2))
        print(n,flush=True);save(rows,False)
    save(rows,True)
def save(rows,done):
    doc=dict(sequence=63,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='041/059/061/062',
      name='Oppositely detuned cascaded χ² mediator pairs cancel induced Kerr self-terms while adding the desired programmable FWM interaction',
      construction='For the folded Bragg channel use C=qP and D=bR, and for the pair-creation channel use C=P S and D=v b. For each process couple two harmonic auxiliary bands m± with phase slips ±Δ to g[C ± iD]. Eliminating the mediators produces −g²|C+iD|²/Δ+g²|C−iD|²/Δ. The self-terms |C|² and |D|² cancel, leaving only the desired cross-product, with real field coupling 2g²/Δ. This offers a route to a sign-selective native FWM-like QND in a multi-band quadratic device even if the usual χ³ Kerr echo proves too expensive. Every coded P comb is fresh, while the two fixed references return over adjacent Walsh slots.',
      hypothesis='Opposite detuning and transverse parity signs create a physical cancellation of data-dependent diagonal phase without antiunitary conjugators. Obtaining enough effective nonlinear slope while keeping four rapidly rotating harmonic intermediates virtual is the likely energy and tolerance limit.',
      falsifier='Integrate all ten complex temporal optical fields with exact ±Δ phase drift, all generated within-guide frequency modes, finite loaded pumps/references and finite harmonic residuals. Test a control with only one detuned mediator, ±1 or ±2 full phase cycles, 1/4/16 times the assumed quadratic slope, 0.3% negative-path coefficient mismatch, and residual intrinsic Kerr. Every harmonic starts in vacuum at each mask and its actual dumped energy is reported. Two separately supplied W and held-out native x; double longitudinal time resolution for small widths.',
      assumptions='This is a virtual photonic mediator construction, not an established device. Both signs of phase mismatch and opposing overlap signs must coexist on two widely separated harmonic spectral bands, with bandwidth, group velocity and efficiency unverified. Effective 0.032/pJ ×slope factor from the archive used for each of four physical vertices rather than presuming a measured hybrid interaction. Ten complex optical field classes, four harmonic mode-selective filters, three fundamental signal rails, two references and one weight comb. Cold program/reuse/inline gain estimated with loaded optical energy; trapped harmonic and restored losses may need separate gain hardware. Quantum noise, filtering crosstalk and unwanted other QPM interactions unqualified.',rows=rows)
    temp=OUT/'proposal-063.tmp';temp.write_text(json.dumps(doc,indent=2)+'\n');temp.replace(OUT/'proposal-063.json')
if __name__=='__main__':main()
