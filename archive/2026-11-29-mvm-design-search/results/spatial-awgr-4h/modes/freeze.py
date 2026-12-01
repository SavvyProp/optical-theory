"""Freeze candidate cards before independent device, matrix and operational stress draws."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import hashlib,json,sys
from weak import HERE
sys.path.insert(0,str(HERE))
from pacer import case
from ring import Config
from quadrature import Front
from challenges import write_priority

def cards():
    path=HERE/'frozen-candidates.json'
    return (json.loads(path.read_text()) if path.exists() else {'candidates':[]})

def freeze(name,source,source_name,rec,reason,group_only=False):
    book=cards();prior=next((x for x in book['candidates'] if x['id']==name),None)
    if prior:return prior
    c=Config(**rec['config']);f=Front(**rec['front']) if rec.get('front') else None
    stamps={k:hashlib.sha256((HERE/k).read_bytes()).hexdigest()[:16] for k in ('ring.py','quadrature.py','duplex.py','fivewave.c','audit.py','electrical.py')}
    row=dict(id=name,frozen_utc=datetime.now(timezone.utc).isoformat(),reason=reason,source=source,source_case=source_name,
             input_evidence_kind='discovery point, new draws scheduled separately',config=asdict(c),front=asdict(f) if f else None,
             input_seed=rec.get('seed'),source_code_hashes_at_freeze=stamps)
    book['candidates'].append(row);path=HERE/'frozen-candidates.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(book,indent=1)+'\n');temp.replace(path);return row

def job(card,suffix,seed,calls=96,streams=1,config=None,front=None,kind='dense',depth=2):
    c=Config(**card['config']);c=replace(c,**(config or {}));f=Front(**card['front']) if card['front'] else None
    if f:f=replace(f,**(front or {}))
    return case(card['id']+'-'+suffix,c,calls,streams,seed,kind=kind,depth=depth,group='frozen independent qualification',engine='quadrature' if f else 'ring',options=asdict(f) if f else {})

def initial():
    opt=list(map(json.loads,(HERE/'adaptive-validation.jsonl').open()));ref=list(map(json.loads,(HERE/'decision-a-96.jsonl').open()))
    ra=next(x for x in ref if x['name']=='serp128-nsp1.6-96R-180000');rq=next(x for x in opt if x['name']=='real256-60k-or90k-full-seeda')
    real=freeze('locked-real128','decision-a-96',ra['name'],ra,'Strong near-unity 50 mm² native one-real-per-tooth control')
    quad=freeze('locked-iq256','adaptive-validation',rq['name'],rq,'Two-component native code, independent arbitrary real W and complete returned 96-input discovery draw below 100 mm²')
    jobs=[job(quad,'seedb',139907),job(quad,'fresh-reusable-fit',832109,96,1,config=dict(reads=1,fresh_matrices=True),front=dict(weight_fit_reuse=True)),
          job(real,'seedb',481105),job(quad,'seedc',671209),job(quad,'resident-reusable-fit',832109,96,1,front=dict(weight_fit_reuse=True)),
          job(real,'seedc',693809,48,1),job(quad,'direct-same-W-as-discovery',rq['seed'],16,1,config=dict(reads=1)),
          job(quad,'10ps-edge',931179,16,1,config=dict(edge_ps=10.,read_gate_ps=10.,read_margin_ps=5.,slot_ps=162.,lap_db=.174,idler_lap_db=.174)),
          job(quad,'differential-output-10fs',931179,16,1,front=dict(bank_delay_jitter_fs=10.,arm_phase_rms=.025)),
          job(quad,'6p6dB-noise',931179,16,1,config=dict(nsp=2.3)),job(quad,'orthogonal',427191,12,1,kind='orthogonal'),
          job(quad,'dark-direction',427191,8,1,kind='near-null'),job(quad,'four-stages',427191,8,1,depth=4)]
    return real,quad,jobs
if __name__=='__main__':
    a,b,jobs=initial();old=list(map(json.loads,(HERE/'new-cases.jsonl').open()));by={j['name']:j for j in old}
    keys=['fivewave-ridge-loaded-0-k64','50mm-quality-edge-0','joint-fivewave-256-rho0.64-0.64-x40','unequal-power-and-guide-apportionment','real256-60k-or90k-small-reservoir-seeda','real256-60k-or90k-fresh-fixed-correction-seeda','fivewave-ridge-loaded-1-k32','50mm-quality-edge-10','quadrature-brightness-return-and-front-4']
    take=[by[k] for k in keys if k in by];order=take[:2]+jobs[:1]+take[2:4]+jobs[1:3]+take[4:7]+jobs[3:5]+take[7:]+jobs[5:];write_priority(order)
