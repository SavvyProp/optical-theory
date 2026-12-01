"""Integrate packed rectangular companion, weak fixed boundaries, and range-limited crest tests."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,program,relative
from rectangular_companion import stage
from resident_boundary import use_boundary
from subvisits import HNU_DATA

def run_stage(w,X,Y,*,k,kb,leak,mismatch,bit,servo,ghz):
    n=len(w);K=len(X);cache=program(w,'dilation');s=cache[3]
    av=(X+1j*Y)/np.sqrt(2);bv=(X-1j*Y)/np.sqrt(2)
    old=None;rc=[];main=[];xx=[];yy=[];p=np.pi/(2*kb);zero=np.zeros(n,complex)
    def decode(a,b):
        xx.append(s*(a+b)/np.sqrt(2));yy.append(-1j*s*(a-b)/np.sqrt(2))
    for j,(a,b) in enumerate(zip(av,bv)):
        dout,b,p,r=use_boundary(b,zero if old is None else old[1],p,kb,servo,j==0,True)
        rc.append(r)
        if old is not None:decode(old[0],dout)
        x0=(a+b)[None,:]/np.sqrt(2);y0=-1j*(a-b)[None,:]/np.sqrt(2)
        u,v,rep=stage(w,x0,y0,k,leak,mismatch,bit,ghz,cached=cache);main.append(rep)
        old=((u[0]+1j*v[0])/(s*np.sqrt(2)),(u[0]-1j*v[0])/(s*np.sqrt(2)))
    dout,_,p,r=use_boundary(zero,old[1],p,kb,servo,False,True);rc.append(r);decode(old[0],dout)
    xx=np.stack(xx);yy=np.stack(yy);denom=2*n*n*K
    pump_boundary=sum(z['pump_fj'] for z in rc)/denom
    sig_boundary=sum(z['gain_fj'] for z in rc)/denom
    Eout=60000*HNU_DATA*np.sum(abs(xx)**2+abs(yy)**2);Ein=60000*HNU_DATA*np.sum(abs(X)**2+abs(Y)**2)
    terminal=Eout*(1-1/s**2)/(.121*denom);routing=(Ein+Eout)*(1-10**(-.3/10))/.121/denom
    pmain=np.mean([r['core_pump'] for r in main]);s_main=np.mean([r['inline'] for r in main])
    return xx,yy,dict(main_pump_fj_mac=pmain,boundary_pump_fj_mac=pump_boundary,main_inline_fj_mac=s_main,boundary_gain_fj_mac=sig_boundary,
        terminal_fj_mac=terminal,hybrid_gain_fj_mac=routing,partial_fj_mac=pmain+pump_boundary+s_main+sig_boundary+terminal+routing,
        maximum_core_pump_distortion=max(r['peak_pump_vector_distortion'] for r in main),maximum_boundary_pump_distortion=max(r['max_pump_vector_deviation'] for r in rc),
        complex_noise_var=main[0]['core_complex_noise_var']+s*s*(2*kb*(10**(.5/10)-1)+2*(10**(.3/10)-1))/60000,
        main_visits=n*k,boundary_visits_per_packed_pair=(K+1)*kb/K,output_peak_coordinate=float(max(np.max(abs(xx)),np.max(abs(yy)))))

def inputs(w,seed,scenario):
    n=len(w);rng=np.random.default_rng(seed+n)
    if scenario=='random':
        X=rng.uniform(-np.sqrt(3),np.sqrt(3),(3,n));Y=rng.uniform(-np.sqrt(3),np.sqrt(3),(3,n))
    else:
        _,_,vt=np.linalg.svd(w);Z=np.vstack((np.ones(n),np.sign(w[0]),np.sign(w[1]),np.sign(vt[0]),(-1)**np.arange(n),np.sign(vt[-1])))*np.sqrt(3)
        X=Z[:3];Y=Z[3:]
        if scenario=='crest_both_input_ports_in_range':
            X=X/np.maximum(1,np.max(abs(X@w.T),axis=1,keepdims=True)/np.sqrt(3))
            Y=Y/np.maximum(1,np.max(abs(Y@w.T),axis=1,keepdims=True)/np.sqrt(3))
    return X,Y

def main():
    rows=[]
    for n in (16,32,48,64,96,128):
        mats=dense(n,261126);ghz=25.
        cases=[(8,4,'scalar_energy'),(16,4,'scalar_energy'),(16,8,'phase_lock'),(24,8,'phase_lock')]
        if n>64:cases=cases[1:3]
        for k,kb,servo in cases:
            for sc in ('random','crest_both_input_ports_in_range','crest_external_only'):
                X,Y=inputs(mats[0],5654,sc);tar=np.concatenate((X,Y))@mats[0].T@mats[1].T
                x=X;y=Y;led=[]
                for w in mats:
                    x,y,v=run_stage(w,x,y,k=k,kb=kb,leak=.03,mismatch=.003,bit=9,servo=servo,ghz=ghz);led.append(v)
                out=np.concatenate((x,y));e=relative(out,tar)
                worst=float(np.max(np.linalg.norm(out-tar,axis=1)/np.linalg.norm(tar,axis=1)))
                noise=np.sqrt((led[1]['complex_noise_var']+np.sum(mats[1]**2)/n*led[0]['complex_noise_var'])/np.mean(abs(tar)**2))
                rows.append(dict(width=n,input_case=sc,reflector_subvisits=k,fixed_boundary_subvisits=kb,scalar_boundary_policy=servo,
                    source_teeth=2*n,spacing_ghz=ghz,source_span_thz=(2*n-1)*.025,full_dense_macs_per_main_traversal=2*n/k,
                    single_core_fabricated_guides=1,fixed_boundary_fabricated_guides=1,main_guides_at_1gvec_s_noninterleaved=int(np.ceil(.32*n*k/2)),
                    loaded_pair=e,worst_column=worst,noise=noise,rss_pair=np.hypot(e,noise),system_partial_fj_mac=np.mean([z['partial_fj_mac'] for z in led]),
                    example_source_peak=float(max(np.max(abs(X)),np.max(abs(Y)))),
                    ideal_next_input_peak=float(max(np.max(abs(X@mats[0].T)),np.max(abs(Y@mats[0].T)))),stages=led))
        print(n,flush=True)
    result=dict(sequence=33,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='029/032',
       name="Cascaded native two-column Householder multiplier with depleted bidirectional converters and legal crest inputs",
       construction="Integrate the exact dense-W QR dilation, transpose-compensated rectangular SFG rotations, two signed input-column optical hybrids, and one weak fixed-tone up/down converter at both physical boundaries. Cascade two different supplied matrices on six independently launched columns. A new pair overlaps the preceding pair's boundary result; explicitly charge pipeline priming, draining and all stored-pump returns. Zero-initialize the dilation modes on each new W.",
       hypothesis="The exact compiler and conjugated compensation may scale more regularly across independent W and widths than the dense inverse-programed two-color family. Closing both native handoffs and probing worst legal inputs can change the result.",
       falsifier="Run three input families: random bounded, coherent/sign/large-singular-vector crests scaled so BOTH stage-input native ranges are legal, and legal initial crests allowed to exceed second-stage range. Test 3% shifted parasitic rows, 0.3% reciprocal mismatch, 9-bit program amplitudes, finite boundary pumps and the native noise budget. Report largest coordinate and worst individual column error separately from pooled RMS.",
       assumptions="Simultaneously phase-matched rectangular transpose channels in one shared nonlinear core plus a fixed native reversal/translation converter. Two spectral hybrid and reversal insertion budgets 0.3dB, all physically traversed colors restored for .5dB at 12.1% wall, .032/pJ 25GHz and 25% source, 60k photons/unit, .8dB pump returns. Fresh weight cost for each matrix and each independent packed pair; only within-mask returns and adjacent fixed boundary pump are credited. Pump/gain/estimated attenuation are priced; QPM mode sorting, warm gain bias, programmable QR signs, carrier locks, actual gain saturation/noise feedback and routing subsystem DC remain open. ASE proxy from both stages is optimistic under nonlinear pump feedback. The lower energy of range-scaled inputs must be read with their corresponding noise/error. Physical guide occupancy uses a 0.32ns noninterleaved revisit and two useful signed columns per packet.",rows=rows)
    (OUT/'proposal-033.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
