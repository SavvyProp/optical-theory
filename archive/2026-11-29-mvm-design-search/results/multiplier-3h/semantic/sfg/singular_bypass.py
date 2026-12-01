"""Take one large singular direction out of the packed SFG matrix core."""
import argparse,json
from math import sqrt
import numpy as np
from packed_lanes import work,solve
from resonant_terminal import design
from singular_converter import threewaves,perturb
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,SOA,COUPLING,sampled_noise
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def evaluate_case(n,k,l,db,seed,profile,second_profile,removed,headroom,bright=60000,mode_error=0.,shared=.7,cols=24):
    g=10**(db/10);slope=4.;up=max(16,4*l)
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));mats=rng.normal(size=(2,n,n));mats/=np.linalg.norm(mats,axis=2,keepdims=True)
    for j,prof in enumerate((profile,second_profile)):
        if prof=='correlated':
            mats[j]=mats[j]*(1-shared)+mats[j,:1,:]*shared;mats[j]/=np.linalg.norm(mats[j],axis=1,keepdims=True)
        if prof=='identical':mats[j]=np.tile(mats[j,0],(n,1))
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@mats[0].T;z=t@mats[1].T
    term_u,term_c=design(l,.99,'selective',4,[.4,.5,.3])
    term=(np.sum(term_c)/sqrt(2*l))**2;term_pj=np.sum(term_u**2)/(.008*slope)
    def plan(w):
        u,s,vh=np.linalg.svd(w,full_matrices=False);r=removed*s[0]
        if headroom=='adaptive' and s[0]<3.:r=0.
        if r:
            h=min(.93,max(r/sqrt(g)*1.02, r/sqrt(g)*(1.45 if headroom=='adaptive' else float(headroom))))
            if h>=1 or r/(sqrt(g)*h)>=1:raise ValueError('Bypass exceeds gain')
            a=np.arcsin(sqrt(r/(sqrt(g)*h)))
            pr=vh[0]*a/(COUPLING*sqrt(slope));pw=-u[:,0].conj()*a/(COUPLING*sqrt(slope))
            cost=2*a*a/(.008*slope)
        else:h=0.;pr=pw=None;cost=0.
        rest=w-r*np.outer(u[:,0],vh[0])
        geff=g*term*(1-h)**2
        p,hi=solve(rest,k,l,slope,geff,0.,1.5,up,12,guard=1.,taploss=.3)
        return p,pr,pw,h,cost,geff,min(hi),s[0],r
    plans=[plan(w) for w in mats]
    def one(q,x,burden,index):
        p,pr,pw,h,_,ge,*_=q
        y,opt,_=work(p,x,slope,ge,up,0.,1.5,'depleted',guard=1.,taploss=.3,port_photons=bright*(1-h))
        if pr is None:return y,opt
        # Identical fixed mode error is used on clean and noisy passes.
        jitter_rng=np.random.default_rng(seed+515+index)
        inp=x.astype(complex)*sqrt(bright*h);zeros=np.zeros((len(x),1),complex)
        _,_,bucket=threewaves(inp,perturb(pr,mode_error,jitter_rng),zeros,COUPLING*sqrt(slope),48)
        out,_,_=threewaves(np.zeros_like(inp,dtype=complex),perturb(pw,mode_error,jitter_rng),bucket,COUPLING*sqrt(slope),48)
        return y+out*sqrt(g*h/bright),opt
    y,popt=one(plans[0],x,True,0);clean2,_=one(plans[1],y,True,1)
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));noise=sqrt(PORT_PHOTONS/bright)
    noisy=one(plans[1],y+sampled_noise(nr,y.shape,g)*noise,True,1)[0]+sampled_noise(nr,y.shape,g)*noise
    amp=n*bright*PHOTON_PJ*(1-1/g)/SOA
    def quote(changes):
        events=(MVMCall(i,n*n,amp,(PumpRead('masks',i if changes else 0,popt+plans[0][4],.99),PumpRead('terminal',0,term_pj,1.))) for i in range(17))
        return evaluate(events,{'masks':ReturnPath(.8),'terminal':ReturnPath(1.7)})
    fresh=quote(True);rep=quote(False)
    return dict(width=n,core_guides=k,core_lanes=l,gain_db=db,seed=seed,profile=[profile,second_profile],removed_fraction=removed,headroom=headroom,
                port_photons=bright,rank_selection_error=mode_error,extracted_singulars=[q[8] for q in plans],largest_singulars=[q[7] for q in plans],
                bypass_power_fractions=[q[3] for q in plans],core_basis=[q[6] for q in plans],core_opt_pj=popt,bypass_opt_pj=plans[0][4],
                fixed_terminal_opt_pj=term_pj,terminal_effective_transfer=term,signal_amplifier_wall_pj=amp,
                complete_cold_fj=fresh['fresh_wall_fj_per_mac'],fresh_W_shared_terminal_fj=fresh['wall_fj_per_mac'],same17_all_fj=rep['wall_fj_per_mac'],
                expected_single=np.sqrt((np.sum(abs(y-t)**2)+(g-1)/bright*y.size)/np.sum(abs(t)**2)),noisy_pair=relative(noisy,z),
                deterministic_pair=relative(clean2,z),target_pair_rms=np.sqrt(np.mean(abs(z)**2)),absolute_noisy_pair_rms=np.sqrt(np.mean(abs(noisy-z)**2)),
                useful_macs=n*n,nominal_guides=k+3,core_visits=int(np.ceil(n/(k*l)))*k,rank_bypass_visits=2 if removed else 0,fixed_terminal_visits=4,
                weight_active_teeth=l*n,rank_mode_teeth=n,terminal_teeth=2*l,matched_mode_physics_ideal=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--width',type=int,default=48);ap.add_argument('--gain',nargs='+',type=int,default=[23,24,25])
    ap.add_argument('--seeds',nargs='+',type=int,default=[101,117,159,211]);ap.add_argument('--brights',nargs='+',type=int,default=[60000,100000]);a=ap.parse_args()
    for g in a.gain:
        for s in a.seeds:
            for pair in [('correlated','correlated'),('correlated','dense'),('dense','correlated')]:
                for removed,hr in [(0,1.4),(1,'adaptive'),(.65,1.4)]:
                    for b in a.brights:
                        print(json.dumps(evaluate_case(a.width,2,3,g,s,*pair,removed,hr,b),allow_nan=False),flush=True)
