"""One BS-FWM branch plus one DFG branch give a full real 2N × 2N operator.

Each native complex tooth z encodes two signed coordinates. Writing the full
real matrix as A z + B conjugate(z) gives two INDEPENDENT complex matrices.
The physical 50:50 splitter and coherent combiner, two pump families, mono
BS-FWM reference, one common fine AWGR and one shared terminal SOA are paid.
"""
import datetime,json
import numpy as np
from scipy.linalg import hadamard
from tile_packet import HERE,HPJ,make_w
from tapered_fit import TaperedFit
from finite_compile import JointCausalTile
from fwm_stage import FWMStage
from taper_holdout import BASE
from local_area import local


def decompose(w):
    n=len(w)//2;rr=w[:n,:n];ri=w[:n,n:];ir=w[n:,:n];ii=w[n:,n:]
    return (rr+ii+1j*(ir-ri))/2,(rr-ii+1j*(ir+ri))/2

def iq(x):
    n=x.shape[-1]//2;return x[...,:n]+1j*x[...,n:]

def reals(z):return np.concatenate([z.real,z.imag],axis=-1)


class IQPair:
    def __init__(self,c,w,device):
        self.c=c;A,B=decompose(w);self.n=len(A);self.m=c['m'];self.F=c['samples'];self.a=10**(-c.get('splitter_excess_db',.20)/20)/np.sqrt(2);self.b=10**(-c.get('combiner_excess_db',.20)/20)/np.sqrt(2);self.coeff=1/(self.a*self.b)
        cc={**c,'loaded_epochs':0};
        if c.get('linear_branch')=='double-DFG':
            from conjugate_linear import DoubleDFG
            self.linear=DoubleDFG(cc,A*self.coeff,device)
        else:self.linear=FWMStage(cc,A*self.coeff,device)
        self.anti=TaperedFit(cc,B*self.coeff,device)
        n=self.n;rng=np.random.default_rng(device+592237);self.training=[]
        for ep in range(c.get('joint_epochs',0)):
            if 2*n&(2*n-1):realX=np.linalg.qr(rng.normal(size=(2*n,2*n)))[0]*np.sqrt(2*n)
            else:realX=hadamard(2*n)*rng.choice([-1,1],2*n);realX=realX[:,rng.permutation(2*n)]
            z=iq(realX);target=self.encode(iq(realX@w.T));actual=np.empty_like(target)
            for begin in range(0,2*n,8):
                raw=self.encode(z[begin:begin+8]);v=len(raw);yd,_,_=self.anti.flow(raw*self.a,None,None,rng,training=True);yf,_,_=self.linear.flow(raw*self.a,None,None,rng,training=True)
                state=np.full((v,self.m),min(30.,c['gain']+c['trim'])*np.log(10)/10);actual[begin:begin+v]=self.anti.amplifier((yf+yd)*self.b,state,rng)[1]
            res=target-actual;self.training.append(float(np.linalg.norm(res)/np.linalg.norm(target)));bias=np.einsum('ba,bqt->aqt',realX,res)/(2*n)
            step=c.get('loaded_step',.60)*self.coeff/2;dA=step*(bias[:n]-1j*bias[n:]);dB=step*(bias[:n]+1j*bias[n:]);JointCausalTile.fit_causal(self.anti,B*self.coeff,dB)
            self.linear.pumps=list(self.linear.effective);self.linear.fit(A*self.coeff,dA);self.linear.program_fields()
        for o in [self.linear,self.anti]:o.c['trim']+=c.get('deployment_trim_db',0.)
        zeros=self.encode(np.zeros((1,self.n)));self.means=[o.flow(zeros,None,None,rng,training=True)[1] for o in (self.linear,self.anti)]
        self.returns=[None,None];self.state=np.full((1,self.m),min(30.,self.anti.c['gain']+self.anti.c['trim'])*np.log(10)/10)

    def encode(self,z):return self.anti.encode(z)
    def decode(self,raw):return self.anti.decode(raw)

    def run(self,x,rng,read):
        total=0j;pump=[];ref=0.;dep=[];R=self.c['reads']
        for i,o in enumerate((self.linear,self.anti)):
            if read%R==0:self.returns[i]=None
            y,ret,s=o.flow(self.a*x,self.returns[i],self.means[i],rng)
            self.returns[i]=ret if R>1 else None
            phase=np.exp(1j*rng.normal(0.,self.c.get('arm_phase_rms',.006),(len(x),self.m,1))) if i else 1.
            total=total+y*phase;pump.append(s['pump_pJ']);ref+=s.get('reference_pJ',0.);dep.append(s['depletion'])
        y,clean,self.state,soa,ase,spill=self.anti.amplifier(self.b*total,self.state,rng)
        return y,clean,np.array([*pump,ref,soa,ase,spill,*dep])


def replay(c,seed,calls=24,kind='dense',load='dense',factory=IQPair):
    n=c['m']*c['k'];rng=np.random.default_rng(seed);W=[make_w(rng,2*n,kind) for _ in range(2)];cir=[factory(c,w,c.get('device_seed',701)+a) for a,w in enumerate(W)]
    errs=[[],[]];dens=[[],[]];gains=[[],[]];records=[[],[]];ans=[]
    for r in range(calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(1,2*n));
        if load=='chirp':x[:]=1.
        z=cir[0].encode(iq(x));truth=x
        for a,o in enumerate(cir):
            local=o.encode(iq(reals(o.decode(z))@W[a].T));truth=truth@W[a].T;expected=o.encode(iq(truth));z,clean,ledger=o.run(z,rng,r)
            gain=np.vdot(local,clean)/max(1e-24,np.vdot(local,local).real);gains[a].append(float(20*np.log10(max(abs(gain),1e-30))));errs[a].append(np.linalg.norm(z-expected)**2);dens[a].append(np.linalg.norm(expected)**2);records[a].append(ledger)
    for a in range(2):
        ar=np.array(records[a]);R=c['reads'];copies=min(c.get('reservoir_interleave',1),R);rd=np.arange(len(ar))%R
        cold=ar[rd<copies].mean(axis=0);hot=ar[rd>=copies].mean(axis=0) if np.any(rd>=copies) else cold
        cost=(copies*cold+(R-copies)*hot)/R;soa,ase=ar[:,3:5].mean(axis=0);yl=2*n
        if c.get('linear_branch') in ('double-DFG','twin-band'):
            life=c['image_lifetime'];fixed=min(c.get('image_copies',1),life);state_index=np.arange(len(ar))%life
            cc=ar[state_index<fixed,2].mean();hh=ar[state_index>=fixed,2].mean() if np.any(state_index>=fixed) else cc
            meanref=(fixed*cc+(life-fixed)*hh)/life
            cost[0]+=meanref-cost[2];cost[2]=meanref
        ans.append(dict(core_fJ_per_real_MAC=float((cost[0]+cost[1]+soa+ase)*1000/yl**2),full_field_rms=float(np.sqrt(sum(errs[a])/sum(dens[a]))),min_local_gain_db=min(gains[a]),median_local_gain_db=float(np.median(gains[a])),DFG_pump_pJ=cost[1],nonconjugating_arm_total_pump_pJ=cost[0],nonconjugating_arm_reference_pJ=cost[2],SOA_pJ=soa,ASE_pJ=ase,training_error=cir[a].training))
    for a,o in enumerate(cir):
        if c.get('record_source_ledger',False) and hasattr(o,'mean'):
            from iq_energy import ledger
            ans[a]['source_frontend']=ledger(o)
        if c.get('record_window',0):
            ln=c['record_window'];windows=[]
            for first in range(0,len(errs[a]),ln):
                end=first+ln;windows.append(dict(first_read=first+1,last_read=min(calls,end),
                    full_field_rms=float(np.sqrt(sum(errs[a][first:end])/sum(dens[a][first:end]))),min_local_gain_db=min(gains[a][first:end])))
            ans[a]['read_windows']=windows
        if getattr(o,'head_history',None):
            h=np.array(o.head_history);base=h[:,0]*h[:,3]**2
            ans[a]['fixed_DFG_head']=dict(mean_nonlinear_pump_depletion_after_passive_loss=float(1-h[:,1].sum()/max(1e-30,base.sum())),
                returned_single_temporal_mode_fraction=float(h[:,2].sum()/max(1e-30,h[:,1].sum())),
                min_pump_incident_relative=float(h[:,0].min()/h[0,0]),last_pump_incident_relative=float(h[-1,0]/h[0,0]),
                cold_topup_pJ=float(h[0,4]),last_topup_pJ=float(h[-1,4]))
    return dict(settings=c,N_real=2*n,N_complex_teeth=n,calls=calls,stage=ans,seed=seed,matrix=kind,load=load,source_support=getattr(cir[0],'source_support',None))


def geometry(c):
    ar=local({**c,'family':'taper','gate_mm':1.9,'pack':2});cost=dict(ar['ledger']);m=c['m'];lead=['guides','couplers_per_site_four','site_trims','exchange_signal_and_idler','signal_holds','idler_holds','pump_facet_landings']
    cost['second_nonlinear_bank']=sum(cost[k] for k in lead);cost['FWM_reference_facets']=2*m*.0381;cost['separate_reference_routing']=m*.15
    cost['FWM_echo_junctions']=m*max(0,c.get('sections',1)-1)*(.35+.06);
    if c.get('linear_branch')=='double-DFG':
        cost['fixed_conjugation_guides']=m*c.get('image_length_mm',6.)*.25
        cost['image_splitters_filters']=m*(.35+.8+.06)
    cost['balanced_split_merge_and_phase']=m*(2*.60/7+.06);area=sum(cost.values());n=2*m*c['k'];tops=2*n*n/ar['issue_ps']
    return dict(site_area_mm2=area,ledger=cost,layout_complete=False,nonlinear_site_banks=2,DFG_sites=3*m if c.get('linear_branch')=='double-DFG' else m,FWM_sections=0 if c.get('linear_branch')=='double-DFG' else m*c['sections'],useful_real_TOPS=tops,TOPS_mm2=tops/area,issue_ps=ar['issue_ps'],AWGR_radix=m,amplifiers=m)


def main():
    rg=np.random.default_rng(8174);w=rg.normal(size=(128,128));a,b=decompose(w);x=np.eye(128);z=iq(x);err=float(np.max(abs(iq(x@w.T)-(z@a.T+z.conj()@b.T))));assert err<1e-13
    (HERE/'wide-iq-basis.json').write_text(json.dumps(dict(real_basis_columns=128,max_abs=err,independent_real_weights=128**2,complex_weights_per_branch=64**2),indent=1))
    p=HERE/'wide-iq-pilot.jsonl';done=set()
    if p.exists():done={v['case'] for v in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for epi,S,ker in [(1.,1,0.),(1.,1,1.),(1.,3,1.),(3.,3,1.),(8.1923,3,1.)]:
            for br,g in [(90000.,27.5),(140000.,26.)]:
                for ep in [0,1]:
                    name=f'E{epi} sec{S} Kerr{ker} B{br} G{g} epochs{ep}'
                    if name in done:continue
                    c={**BASE,'m':8,'k':8,'stride':15,'cg_steps':8,'cg_extra_bins':4,'brightness':br,'gain':g,'joint_epochs':ep,'exchange_pJ':epi,'sections':S,'kerr':ker,'steps':18,'junction_db':.10,'kerr_mismatch':.05,'nsp':1.6,'deployment_trim_db':.25}
                    try:
                        with np.errstate(over='raise',invalid='raise'):r=replay(c,7169103,12)
                    except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
                    out.write(json.dumps(dict(case=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geometry(c),result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
