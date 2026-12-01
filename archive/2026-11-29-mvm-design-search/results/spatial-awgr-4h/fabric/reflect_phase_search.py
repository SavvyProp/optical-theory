"""Time-boxed, matrix-independent design of static phases after conditional PBSs.

Minimize the expected weak pump power needed for all rows and addresses of an
arbitrary row-normalized dense matrix. Each randomized restart and local phase
mutation is evaluated on the entire native coefficient map. No input/weight
test vectors are supplied to the objective. These masks can be reused for new
matrices. Promoted settings are evaluated separately with loaded optical pumps.
"""
import argparse,datetime,gzip,json,random,time
from pathlib import Path
import numpy as np
from scipy.linalg import lu_factor,lu_solve
from banked_star import NativeBanks
from bank_holdouts import setup
from reflective import source_native,adjoint_terminal
HERE=Path(__file__).resolve().parent

def score(op,ps,pi):
    h,F,S,V=op.h,op.f,op.sites,op.passes;B=h*h*F;sm=op.junction;src=source_native(op);out=adjoint_terminal(op)
    Ms=np.exp(1j*ps[:,None])*sm.Es[sm.wire]*op.ds;Mi=np.exp(1j*pi[:,None])*sm.Ei[sm.wire]*op.di
    xf=src.copy();outt=np.empty((V,h,S),complex);outt[-1]=out
    for t in range(V-2,-1,-1):outt[t]=outt[t+1]@Mi
    aa=np.zeros((h,h,F,V,S),complex);step=np.exp(-2j*np.pi*op.grid/op.n)
    for t in range(V):
        aa[:,:,:,t,:]=np.einsum('os,sif->oifs',outt[t],xf.conj())
        xf=np.einsum('ab,bif->aif',Ms,xf,optimize=True)*step
    A=aa.reshape(B,B)
    sv=np.linalg.svd(A,compute_uv=False);cond=float(sv[0]/max(1e-15,sv[-1]))
    return float(np.mean(1/np.maximum(sv,1e-15)**2)),cond

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='junction-phase-search');ap.add_argument('--cost',default='ordinary');ap.add_argument('--seed',type=int,default=991957);aa=ap.parse_args()
    deadline=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    rg=np.random.default_rng(aa.seed);log=HERE/(aa.name+'.jsonl.gz');status=HERE/(aa.name+'-state.json');families=[]
    if aa.cost=='ordinary':
        pairs=[('one-64',2),('one-128',2),('two-64',2),('one-64-compact',2),('one-180',2),('two-108',2),('two-64',8)]
    else:pairs=[('two-128',2),('two-128',8),('four-32-wide-pitch',2),('one-192',2),('two-180',2),('two-64-compact',2)]
    for name,g in pairs:
        for er in [10.,15.,20.,25.,32.]:
            fam=f'{name}-g{g}-e{er:g}';c,_=setup(name,'reflective-center');c.update(partial=g,junction_er_s_db=er,junction_er_i_db=er,junction_angle_sigma=.001,defer_program=True,
                      junction_phase_style='zero',fit_steps=0);op=NativeBanks(c,None,79103);ref,_=score(op,np.zeros(op.sites),np.zeros(op.sites));families.append((fam,op,ref))
    bests={};n=0
    if status.exists():
        last=json.loads(status.read_text());n=last['trials'];bests=last['best']
    while time.time()<deadline:
        fam,op,ref=families[n%len(families)];B=op.sites
        prior=bests.get(fam,{});style='fresh'
        if prior and rg.random()<.80:
            ps=np.array(prior['phase_s']);pi=np.array(prior['phase_i'])
            mask=rg.random(2*B)<rg.choice((1/(2*B),.12,.35,.55));scale=rg.choice((.03,.11,.35,.8,2.));dx=mask*rg.standard_normal(2*B)*scale
            if not mask.any():dx[rg.integers(2*B)]=scale
            ps+=dx[:B];pi+=dx[B:];style='local'
        else:
            ps=rg.uniform(-np.pi,np.pi,B);pi=rg.uniform(-np.pi,np.pi,B)
            if rg.random()<.35:pi=ps.copy();style='common'
        loss,k=score(op,ps,pi)
        row=dict(family=fam,iteration=n,style=style,expected_power=loss,zero_phase_power=ref,
                 normalized_to_zero_db=float(10*np.log10(loss/ref)),condition=k)
        if not prior or loss<prior['expected_power']:
            row.update(phase_s=(ps%(2*np.pi)).tolist(),phase_i=(pi%(2*np.pi)).tolist());bests[fam]=row.copy()
        with gzip.open(log,'at',compresslevel=3) as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
        n+=1
        if n%5==0:
            tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=n,updated=time.time(),best=bests),indent=1)+'\n');tmp.replace(status)
    status.write_text(json.dumps(dict(trials=n,updated=time.time(),best=bests,finished=True),indent=1)+'\n')
if __name__=='__main__':run()
