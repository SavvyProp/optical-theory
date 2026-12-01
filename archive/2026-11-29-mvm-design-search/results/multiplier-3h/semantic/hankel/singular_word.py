"""Calibrate a reused strong-conversion word to act linearly on every Hankel singular mode."""
import json
from datetime import datetime,timezone
from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares
from reflectors import OUT,dense,relative
from hankel_fourier_sum import compile_slots
from subvisits import HNU_DATA,HNU_IDLER

def transfer(sv,phase,area):
    q=np.ones_like(sv,dtype=complex);a=np.zeros_like(q);c=np.cos(area*sv);t=np.sin(area*sv)
    for phi in phase:
        z=np.exp(1j*phi)
        q,a=c*q-t*z.conjugate()*a,c*a+t*z*q
    return a

@lru_cache(None)
def word(L,rho,kind):
    ss=np.linspace(0,1,49)
    if kind=='equal':return np.zeros(L),np.arcsin(rho)/L
    rng=np.random.default_rng(891+L+int(100*rho))
    def residual(v):
        am=v[-1];phase=v[:-1]
        diff=transfer(ss,phase,am)-rho*ss
        # Weak area regularizer breaks otherwise-equivalent high-power words.
        return np.r_[diff.real,diff.imag,.001*am]
    leads=[]
    for j in range(8):
        x=np.r_[rng.uniform(-np.pi,np.pi,L) if j else np.zeros(L),np.arcsin(rho)/L*(1+j/3)]
        r=least_squares(residual,x,bounds=(np.r_[np.full(L,-10*np.pi),.001],np.r_[np.full(L,10*np.pi),4.]),max_nfev=300)
        leads.append((np.linalg.norm(r.fun),r.x))
    v=min(leads,key=lambda a:a[0])[1]
    return v[:-1],v[-1]

def prep(w,outside):
    n=len(w);bits=np.arange(n);masks,pumps=compile_slots(w,real_output=False);pro=[]
    for src,h in zip(masks,pumps):
        hp=h[np.add.outer(bits,bits)];norm=np.linalg.norm(hp,2)
        rows=np.arange(-n+1,2*n-1) if outside else bits;upper=rows[:,None]+bits
        amp=np.where((rows>=0)&(rows<n),1.,outside)
        H=amp[:,None]*np.where((upper>=0)&(upper<2*n-1),h[upper.clip(0,2*n-2)],0.)/norm
        u,d,vt=np.linalg.svd(H,full_matrices=False)
        if outside:u=u[n-1:2*n-1]
        pro.append((src,h,norm,u,d,vt))
    return pro

def runop(pro,rho,phase,a):
    n=len(pro);T=sum(z[2] for z in pro);op=np.zeros((n,n),complex);sum_p=0.
    for src,h,norm,u,d,vt in pro:
        z=(u*transfer(d,phase,a))@vt
        op+=norm*z*src[None,:]/rho
        sum_p+=np.vdot(h,h).real/norm**2*a*a
    # Before calibrated terminal gain, physical amplitudes are divided by T/rho.
    return op,sum_p,T/rho

def main():
    rows=[]
    for n in (8,16,32,64,96,128):
        mats=dense(n,261126)
        programs=[[prep(w,e) for w in mats] for e in (0.,.1,1.)] if n<=64 else [[prep(w,e) for w in mats] for e in (0.,.1)]
        for rho in (.2,.5,.8,.95):
            for L,style in [(1,'equal'),(3,'equal'),(3,'optimized'),(5,'optimized'),(9,'equal')]:
                phase,area=word(L,rho,style)
                A,p,S=runop(programs[0][0],rho,phase,area)
                B,_,Z=runop(programs[0][1],rho,phase,area)
                stress={}
                for e,pg in zip((0.,.1,1.),programs):
                    aa,_,_=runop(pg[0],rho,phase,area);bb,_,_=runop(pg[1],rho,phase,area)
                    stress[str(e)]=dict(single=relative(aa,mats[0]),pair=relative(bb@aa,mats[1]@mats[0]))
                # Each new supplied H has one cold incident pulse. Its scalar
                # phase is changed on optical return without reloading weights.
                pump=1000*p*(1+(L-1)*(1-.99*10**(-.8/10)))/(.032*.25*n*n)
                # All distributed branch photons sum to the original input count.
                # Single-color/upper-color bounds bracket occupancy through L.
                inline_low=L*60000*HNU_DATA*(1-10**(-.5/10))/(.121*n)
                inline_high=inline_low*HNU_IDLER/HNU_DATA
                termA=60000*HNU_DATA*(1-1/S**2)/(.121*n);termB=60000*HNU_DATA*(1-1/Z**2)/(.121*n)
                var=(S*S*(L*(10**(.5/10)-1)+1)-1 +Z*Z*(L*(10**(.5/10)-1)+1)-1)/60000
                # Separate cold single-tone native frequency conversion.
                fixed=1000*(np.pi/2)**2/(.032*.25*n*n)
                rows.append(dict(width=n,source_teeth=2*n-1,full_complex_slots=n,subvisits=L,main_traversals=n*L,
                  response=style,target_useful_gain=rho,area=area,pump_phase_word=phase.tolist(),
                  maximum_scalar_response_nonlin=float(np.max(abs(transfer(np.linspace(0,1,801),phase,area)/rho-np.linspace(0,1,801)))),
                  pre_restoration_field_scale=S,fresh_main_pump_fj_mac=pump,inline_bounds=[inline_low,inline_high],
                  average_terminal=.5*(termA+termB),cold_fixed_translator=fixed,partial_lower_fj_mac=pump+inline_low+.5*(termA+termB)+fixed,
                  conditional_two_stage_complex_amp_noise=np.sqrt(var),stress=stress))
        print(n,flush=True)
    d=dict(sequence=46,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='018/032/archive:models/hankel_fourier_sum.py',
      name="Linearize fully used strong Hankel branches by reusing each physical pump with scalar phase commands",
      construction="Use the archive's N full-complex Fourier-mask Hankel sum, which writes arbitrary W on complex x without a quadrature projection. For branch H_j choose t_j=||H_j||₂, split and recombine with field coefficients sqrt(t_j/T), T=sum t_j. The physical forward device for each singular value σ of H_j/t_j is a two-color rotation. Repeat the identical pump L times while setting only its scalar phase. Optimize the scalar word so cross amplitude approximates rho*σ over [0,1]. All singular modes share the same word and no arbitrary SVD mode router is needed. The weighted physical output is rho W x/T. Charge terminal restoration to T/rho then use one fixed frequency translator and reversal for the original ordered native data port.",
      hypothesis="A strong Hankel SFG factor can perform almost linear field multiplication despite sine saturation, by tuning a short two-color interference sequence and preserving all selected idler modes. Reused words also work for a newly changing matrix, while the archive's universal additive representation avoids learning a factor-generated target.",
      falsifier="Compile two independently supplied dense W at widths through 128. For each actual Hankel matrix compute its full singular decomposition only to simulate physical coupled modes. Re-open all nominally unused raw output frequencies with 10%/100% participation and propagate them through the same word before output projection. Track the real native output field, active gain and cold pump. Hardware acts on whole combs without explicitly diagonalizing H.",
      assumptions="All N Fourier slots with N outputs are required for full-complex native handoff in this branch family. Source 2N−1 addresses at 25GHz and .032/pJ, 25% wall, .8dB+1% return per repeated mask, conditional 12.1% inline and terminal gain. Data split and temporal addition coefficients depend on t_j; their support hardware, loss, and auxiliary buffering are unpriced. Inline restoration bounds assume optimistically no excess splitter losses and independent quantum-limited amplification; signal loss across every N-way temporal branch before coherent collection needs exact noise tracing. One cold scalar boundary converter priced, single-width x. No claimed depletion immunity or cross-column savings until tested.",rows=rows)
    (OUT/'proposal-046.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
