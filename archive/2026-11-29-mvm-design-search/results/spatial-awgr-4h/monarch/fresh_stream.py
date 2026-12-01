"""Each issued column gets two genuinely newly drawn dense matrices on the same chips.

No physical basis frames between matrices. Only pump programming changes. SOA gain,
uncleared signal/idler and the matrix-INDEPENDENT conjugator pump continue across
calls. This measures both startup and steady fixed-pump economics; the native
input and every interstage temporal sample stay optical. Each high-comb writing
cost and nullable electronic program-generation cost are exposed separately.
"""
import argparse,datetime,json
import numpy as np
from tile_packet import HERE,make_w,HPJ
from iq_pair import iq,reals
from iq_energy import ledger
from independent_holdouts import specs

def cold_ledger(o,c):
    from source_frontend import SourceTaper
    rng=np.random.default_rng(61017);zero=o.encode(np.zeros((1,o.n)));mean=o.flow(zero,None,None,rng,training=True)[1]
    if isinstance(o,SourceTaper):o.finalize_return(mean);d=o.source_ledger
    else:
        o.mean=mean;d=ledger(o)
        return d['cold']['flat_private_pJ'],d['complex_written'],mean
    return d['cold']['per_mask_flat_comb_pJ'],d['complex_programmed_coefficients'],mean

def stream(label,spec,seed,device,count):
    _,base,cls,g,wide=spec;c={**base,'reads':1,'loaded_epochs':0,'joint_epochs':0,'return_calibration':'nominal','device_seed':device,'record_source_ledger':True,'issue_ps':g['issue_ps']}
    if c.get('calibration_trim_db') is not None:c['trim']=c['calibration_trim_db']
    m=c['m'];n=m*c['k']*(2 if wide else 1);rng=np.random.default_rng(seed);st=[None,None];old=[None,None];gains=[[],[]];records=[[],[]];error=np.zeros(2);den=np.zeros(2)
    for i in range(count):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(1,n));truth=x
        for a in range(2):
            w=make_w(rng,n,'dense');o=cls(c,w,device+a);prior=old[a]
            if prior is not None:
                for key in ['last_clear','last_pair','state','gain_state','counter','image_returns']:
                    if hasattr(prior,key):setattr(o,key,getattr(prior,key))
            if a==0:z=o.encode(iq(x) if wide else x)
            truth=truth@w.T
            if wide:
                local=o.encode(iq(reals(o.decode(z))@w.T));target=o.encode(iq(truth));out,clean,stat=o.run(z,rng,i)
                matched=stat[1];fixed=stat[2];amp=stat[3]+stat[4]
                ld=ledger(o);flat=ld['cold']['flat_private_pJ'];writes=ld['complex_written']
                if c.get('inner_tours',1)>1:
                    # All actual high drives have the same per-slot spectral shape,
                    # only their amplitude differs between fill and intra-vector top-up.
                    flat=matched*flat/ld['cold']['matched_source_pJ']
            else:
                o.c['trim']+=c.get('deployment_trim_db',0.);local=o.encode(o.decode(z).conj()@w.T);target=o.encode(truth);flat,writes,mean=cold_ledger(o,c)
                if st[a] is None:st[a]=np.full((1,m),min(o.c['cap_gain'],o.c['gain']+o.c['trim'])*np.log(10)/10)
                raw,_,stats=o.flow(z,None,mean,rng);out,clean,st[a],amp0,ase,_=o.amplifier(raw,st[a],rng)
                matched=stats['pump_pJ'];fixed=0.;amp=amp0+ase
                if c.get('tours',1)>1:
                    # Resident in a single column. Private flat shape Cauchy cost
                    # cannot use an unrolled fully cold estimate as an equality.
                    field=np.array(o.pumps);spec=np.fft.fft(field,axis=-1)/o.fs;energy=abs(spec)**2;active=energy>(energy.max()*1e-18)
                    ratio=(energy.max(axis=-1)*active.sum(axis=-1)).sum()/energy.sum()
                    flat=matched*ratio;writes=int(writes/c['tours'])
            gain=np.vdot(local,clean)/max(1e-30,np.vdot(local,local).real);gains[a].append(float(20*np.log10(max(abs(gain),1e-30))))
            error[a]+=np.sum(abs(out-target)**2);den[a]+=np.sum(abs(target)**2);records[a].append((float(matched),float(fixed),float(amp),flat,writes));old[a]=o;z=out
    result=[]
    for a in range(2):
        rows=records[a];matched,fixed,amp=np.array([x[:3] for x in rows]).mean(axis=0)
        flat=np.mean([r[3] for r in rows]) if rows[0][3] is not None else None
        frozen=rows[0][1];hot=np.mean([r[1] for r in rows[1:]]);life=c.get('image_lifetime',1);fixed_long=(frozen+(life-1)*hot)/life
        result.append(dict(actual_starting_empty_core_fJ_MAC=1000*(matched+fixed+amp)/n**2,
            recurrent_fixed_pump_core_fJ_MAC=1000*(matched+fixed_long+amp)/n**2,matched_W_pump_pJ=matched,actual_fixed_pump_pJ=fixed,fixed_lifetime_pJ=fixed_long,
            isothermal_SOA_ASE_pJ=amp,private_flat_with_ideal_shaper_fJ_MAC=1000*(flat+fixed_long+amp)/n**2 if flat is not None else None,
            fresh_complex_writes=int(np.mean([r[4] for r in rows])),full_field_rms=np.sqrt(error[a]/den[a]),min_local_gain_db=min(gains[a]),
            median_local_gain_db=float(np.median(gains[a])),incremental_native_laser_fJ_per_MAC=c['brightness']*HPJ*1000/(.25*n)))
    return dict(case=label,seed=seed,device_layer_seeds=[device,device+1],N_real=n,fresh_matrices=2*count,fresh_vectors=count,settings=c,layout=g,stage=result,
        weight_source_boundary='Direct supplied matched optical weights, or reported private flat-comb shaping. Digital design, loading circuits, filters, amplifier DC and controls are additional.',
        actual_frames_after_each_reload=0,readymade_weight_source=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--count',type=int,default=12);args=ap.parse_args();allpts={v[0]:v for v in specs()};fn=HERE/'genuine-fresh-stream.jsonl';done=set()
    if fn.exists():done={(v['case'],v['seed']) for v in map(json.loads,fn.open())}
    with fn.open('a',buffering=1) as out:
        for seed,device in [(91374917,184991),(81041831,197523)]:
            for lab in ['A64-fresh','time128-fresh','wide-fold128-offline','tour64-fresh']:
                if (lab,seed) in done:continue
                try:
                    with np.errstate(over='raise',invalid='raise'):v=stream(lab,allpts[lab],seed,device,args.count)
                    json.dumps(v,allow_nan=False)
                except (ValueError,ArithmeticError) as e:v=dict(case=lab,seed=seed,failed=str(e))
                v['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();out.write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
