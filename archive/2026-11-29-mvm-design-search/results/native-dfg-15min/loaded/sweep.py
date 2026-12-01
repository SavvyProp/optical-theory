import argparse,datetime,itertools,json,time
from study import HERE,evaluate,logrow
parser=argparse.ArgumentParser()
parser.add_argument('lane',type=int)
args=parser.parse_args(); lane=args.lane
dl=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
seen=set()
keylist=('branches','gain_db','brightness','retained_amplitude','return_loss_db','seed','calls','up','steps','slope_per_pj')
out='sweep-'+str(lane)+'.jsonl'
if (HERE/out).exists():
 for l in (HERE/out).read_text().splitlines():
    r=json.loads(l);seen.add(tuple(r[k] for k in keylist))
def test(B,db,br,u,loss,seed,calls=8,up=4,steps=2,sl=.032):
    args=(B,db,br,u,loss,seed,calls,up,steps,sl)
    if args in seen:return
    if time.time()>dl:raise SystemExit
    t=time.time()
    row=evaluate(B,db,br,sl,seed,calls,3,up,loss,u,7,steps,.10)
    row['elapsed_s']=time.time()-t;row['finished_unix']=time.time()
    logrow(row,out);seen.add(args)
    print(B,db,br,u,loss,seed,calls,round(row['pair_rms'],3),[round(v,2) for v in row['wall_fj_mac']],flush=True)
B=(2,4,8)[lane]
loss={2:2.10,4:1.08,8:.8}[B]
for db,br in [(27,180000),(28,130000),(27,125000),(26,125000),(28,180000),(29,220000),(24,100000),(26,180000),(26,75000),(25,110000),(27,95000)]:
    test(B,db,br,.72,loss,101)
for db,br in [(27,125000),(28,130000),(26,125000),(27,180000)]:
    test(B,db,br,.85,loss,101,24)
    test(B,db,br,.85,loss,36117,24)
while time.time()<dl:
    rows=[json.loads(l) for l in (HERE/out).read_text().splitlines()]
    def score(r):
        billed=max(c+(w-c)/24+a for c,w,a in zip(r['refresh_weight_fj_mac'],r['cold_weight_fj_mac'],r['amp_fj_mac']))
        return billed+max(0,r['pair_rms']-.15)*150+max(0,-min(r['weak_native_gain_min_db'])-.1)*2
    eligible=[r for r in rows if r['calls']>=24 and r['slope_per_pj']==.032]
    win=min(eligible or rows,key=score)
    moves=[]
    bestloss={2:2.10,4:1.08,8:.8}[B]
    for seed in (101,36117):
        if not any(r['calls']>=24 and r['up']>=8 and r['seed']==seed for r in rows):
            moves.append((win['gain_db'],win['brightness'],win['retained_amplitude'],bestloss,seed,24,8,4,.032))
    for seed in (101,36117):
        moves.append((win['gain_db'],win['brightness'],win['retained_amplitude'],bestloss,seed,24,4,2,.008))
    for off,fac,co,lossmul in [(0,1,.88,1),(0,1,.80,1),(0,1,.86,1),(.5,1,.83,1),(-.5,.85,.83,1),(0,.85,.83,1),(0,1,.83,.75),(0,1,.83,1.25)]:
        for seed in (101,36117):
            moves.append((max(20,min(29,win['gain_db']+off)),max(60000,round(win['brightness']*fac/1000)*1000),co,round(bestloss*lossmul,3),seed,24,4,2,.032))
    for move in moves:
        if (B,*move) not in seen:test(B,*move);break
    else:break
