"""Reuse one time-ordered dual-quadrature pump program during a single dense real MVM.

A fixed conjugating head emits the correlated original/image pair once. The same
program, signal pair and stationary idler then revisit M physical DFGs on J tours.
Every 2M weight slots return to their original (site, phase) after one data tour.
Fresh W still reuses that stored high packet within its own independent vector.
"""
import datetime,json
import numpy as np
from tile_packet import HERE
from temporal_twin import TemporalTwin,geometry as default_geometry
from temporal_study import panel
from iq_pair import replay

class ResidentIQ(TemporalTwin):
    def factor(self,t,b):
        c=self.c;m=self.m;J=c['inner_tours'];ds=10**(-c.get('lap_db',.15)/20);di=10**(-c.get('idler_lap_db',.10)/20)
        if hasattr(self,'die'):
            from material_tile import cold
            act=self.tap*10**(-cold(self.die)[0]/20)+(1-self.tap)*self.bypass;ds*=act;di*=act
        ts=t+np.arange(J)*m
        return float(np.sum(ds**ts*di**(2*(m*J-1-ts)+1-b)))

    def flow(self,raw,ret,mean,rng,training=False):
        c=self.c;m=self.m;F=self.fs;v=len(raw);J=c['inner_tours'];sn,_,mono=self.composite(raw,rng,training);signals=[sn[0].copy(),sn[1].copy()];idl=np.zeros_like(signals[0]);new=[];cost=inc=left=0.
        if c.get('model_clear',False) and hasattr(self,'last_pair') and not training:
            leak=10**(-c['reset_db']/20);signals[0]+=leak*self.last_pair[0];signals[1]+=leak*self.last_pair[1];idl+=leak*self.last_pair[2]
        di=10**(-c.get('idler_lap_db',.10)/20);ds=10**(-c.get('lap_db',.15)/20);r=c['coupler'];alpha=r*10**(-c['pump_db']/20);src=np.sqrt(1-r*r)
        high=1.
        if hasattr(self,'die'):
            from material_tile import cold
            high=10**(-cold(self.die)[1]/20)
        if ret is not None:
            for j,mask in enumerate(self.pumps):
                drive=mask-alpha*high*mask;pp=np.ascontiguousarray(drive+alpha*ret[j]*np.exp(1j*rng.normal(0,c['return_phase'],(v,m,1))))
                zz=np.zeros_like(pp);ii=np.zeros_like(pp);self.evolve(zz,ii,pp);cost+=np.sum(abs(drive/src)**2)/F;new.append(pp)
        for visit in range(m*J):
            for b in [0,1]:
                j=2*(visit%m)+b;mask=self.pumps[j]
                if visit<m and ret is None:drive=mask;pp=np.broadcast_to(mask,(v,m,F)).copy()
                else:
                    drive=mask-alpha*high*mask;phase=0. if training else c['return_phase'];pp=drive+alpha*new[j]*np.exp(1j*rng.normal(0,phase,(v,m,1)))
                pp=np.ascontiguousarray(pp);sg=np.ascontiguousarray(signals[b]);idl=np.ascontiguousarray(idl);cost+=np.sum(abs(drive/src)**2)/F;inc+=np.sum(abs(pp)**2)
                self.evolve(sg,idl,pp);left+=np.sum(abs(pp)**2)
                if len(new)<2*m:new.append(pp)
                else:new[j]=pp
                if visit+1<m*J:sg*=ds*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
                if visit+1<m*J or not b:idl*=di*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
                signals[b]=np.roll(sg,1,axis=1)
        if c.get('model_clear',False) and not training:self.last_pair=(signals[0],signals[1],idl.copy())
        if training:new=[a.mean(axis=0) for a in new]
        return idl*self.port/self.norm,new,dict(pump_pJ=float(cost/(self.slope*.25)),mono_pJ=mono,depletion=float(1-left/max(1e-30,inc)))

def geometry(c):
    g=default_geometry(c);m=c['m'];n=2*m*c['k'];J=c['inner_tours'];issue=(J+1)*m*c['clock_ps'];T=2*n*n/issue
    g.update(issue_ps=issue,issue_pattern_ps=[issue],useful_real_TOPS=T,TOPS_mm2=T/g['site_area_mm2'],matrix_guide_visits=2*m*m*J,
        real_MACs_per_programmable_guide_traversal=n*n/(2*m*m*J),useful_tours=J,blank_tours=1,distinct_matrix_mask_slots=2*m*m,
        fiber_mask_period_ps=m*c['clock_ps'],external_pump_storage_m=.0002*m*c['clock_ps'],input_conjugators_per_vector=m)
    return g

def configs():
    base=next(panel())[1]
    for R in [1,96]:
        for J in [2,3,4]:
            for B,G,k,eta in [(90000.,27.,.60,.12),(145000.,26.,.65,.12),(70000.,25.,.65,.12)]:
                for e in [0,1]:
                    c={**base,'inner_tours':J,'reads':R,'coupler':.55 if R==1 else .78,'image_conversion':k,'image_slope':eta,'brightness':B,'gain':G,'joint_epochs':e,
                      'cg_steps':7,'steps':4,'image_cells':2,'deployment_trim_db':.45,'strict_source':True,'image_idler_walk_ps':.20,'nsp':1.6}
                    g=geometry(c);c['issue_ps']=g['issue_ps'];yield f'R{R} J{J} B{B} G{G} e{e}',c,g

def main():
    p=HERE/'resident-iq-pilot.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as f:
        for tag,c,g in configs():
            if tag in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,77349017,12,factory=ResidentIQ)
                json.dumps(r,allow_nan=False)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            f.write(json.dumps(dict(case=tag,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
