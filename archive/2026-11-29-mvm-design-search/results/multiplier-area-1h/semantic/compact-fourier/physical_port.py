"""Compare one and two physical port filters, carrying the whole sampled field between MVMs."""
import json
from math import sqrt
from pathlib import Path
from datetime import datetime
import time
import numpy as np
from scipy.signal import resample
from simultaneous import HERE, Fold, field_windows, GEOMETRIES
from loaded_amplifier import Amplifier
from inverse_program import PHOTON_PJ, SOA


def filter_packet(field, n, padding, roll, insertion_db):
    # A flat-phase continuous bandpass on a single isolated 40 ps field. Longer
    # frames represent the empty space around a packet and resolve filter edges.
    size=field.shape[-1]
    frames=8
    t=np.zeros((len(field),size*frames),complex)
    window=slice(3*size,4*size)
    t[:,window]=field
    f=np.fft.fftfreq(frames*size,1/size)
    q=np.minimum((f+.5+padding)/roll+.5,(n-.5+padding-f)/roll+.5)
    transfer=(.5-.5*np.cos(np.pi*np.clip(q,0,1)))*10**(-insertion_db/20)
    y=np.fft.ifft(np.fft.fft(t)*transfer)
    within=y[:,window]
    tails=np.maximum(0.,np.sum(abs(y)**2,axis=1)-np.sum(abs(within)**2,axis=1))/size
    return within,tails


def full_gain(field, amp, rng):
    size=field.shape[-1]
    en=abs(field)**2*amp.pb*PHOTON_PJ/size
    running=np.cumsum(en,axis=1)
    initial=np.exp(amp.state[:,None])
    emitted=amp.sat*np.log1p(initial*np.expm1(running/amp.sat))
    delta=np.diff(emitted,axis=1,prepend=0.)
    instant=np.divide(delta,en,out=np.broadcast_to(initial,en.shape).copy(),where=en>1e-20)
    instant=np.maximum(1.,instant)
    clean=field*np.sqrt(instant)
    random_field=(rng.standard_normal(field.shape)+1j*rng.standard_normal(field.shape))/sqrt(2.)
    noisy=clean+random_field*np.sqrt(size*amp.nsp*(instant-1.)/amp.pb)
    added=emitted[:,-1]-running[:,-1]
    amp.state=amp.available+(amp.state-added/amp.sat-amp.available)*amp.rho
    return clean,noisy,np.mean(added)/SOA


def evaluate(parent, extra_filter, padding, calls, bias_increment_db=0., roll=2.):
    base=json.loads((HERE/parent).read_text())
    p=base['params'];n=p['width'];k=p['branches'];seed=p['seed'];br=p['brightness'];streams=3
    rg=np.random.default_rng(np.random.SeedSequence([seed,n]));noise=np.random.default_rng(seed+44231)
    weights=rg.normal(size=(2,n,n));weights/=np.linalg.norm(weights,axis=-1,keepdims=True)
    columns=rg.uniform(-sqrt(3),sqrt(3),(calls,streams,n))
    learner=np.random.default_rng(seed+722);parts=[];amps=[];receipts=[]
    h=n//(2*k)
    ends=[((b+1)*h)%n for b in range(2*k)]
    win=field_windows(1.5,.03,40.,samples=20*n,width=n,ends=ends);win[-1]=1.
    win=(win*10**(-.3/20)).reshape(k,2,20*n)
    for i,w in enumerate(weights):
        stage=Fold(w,k,2,1,p['gain'],br,p['slope'],.7,.03,40.,.03,streams,seed+31*i,
                   angle=p['angle'],tone_loss=p['tone_loss'],store=p['store'],switch_fill=p['switch_fill'],
                   tight=p.get('tight',False),return_coeff=p['coupler'],weight_loss=p['weight_loss'],
                   vector_period_ps=p['period'],branch_window_transmission=win,shared_ring_switch=p.get('shared_ring_switch',False))
        stage.train(learner.uniform(-sqrt(3),sqrt(3),(24,n)))
        learner.uniform(-sqrt(3),sqrt(3),(5,streams,n))
        amp=Amplifier(n,stage.ga,br,30.,30.,.35,3.01,1.,streams)
        gain_bias=(base['raw']['calibration_bias_db'][i][0]+bias_increment_db)*np.log(10)/10
        amp.available=min(30*np.log(10)/10,amp.available+gain_bias)
        amp.state=np.minimum(amp.state+gain_bias,amp.available)
        capture=[]
        stage.output_filter_probe=capture.append
        receipts.append(capture);parts.append(stage);amps.append(amp)
    numerator=denominator=projected=tail_sum=oob=0.
    gains=[[],[]];cost=np.zeros(2)
    for x in columns:
        y=x
        target=x@weights[0].T@weights[1].T
        for i,(stage,amp,capture) in enumerate(zip(parts,amps,receipts)):
            local=y[:,:n]@weights[i].T
            pp=stage.paid;tp=stage.term.charge
            stage.before(y)
            raw=capture.pop()/sqrt(br)
            full=resample(np.fft.ifft(raw)*raw.shape[-1],48*n,axis=-1)
            if extra_filter:
                full,_=filter_packet(full,n,(stage.band_offset-n)/4.,2.,.3)
            clean,noisy,added=full_gain(full,amp,noise)
            cleaned,_=filter_packet(clean,n,padding,roll,.3)
            field,tails=filter_packet(noisy,n,padding,roll,.3)
            native=(np.fft.fft(cleaned)/cleaned.shape[-1])[:,:n]
            gains[i].extend(20*np.log10(abs(np.sum(native*local.conj(),axis=1))/np.sum(abs(local)**2,axis=1)))
            cost[i]+=((stage.paid-pp+stage.term.charge-tp)/.25+added)*1000/(n*n*calls)
            y=np.fft.fft(resample(field,stage.ns,axis=-1))/stage.ns
        measured=np.fft.fft(field)/field.shape[-1]
        err=np.sum(abs(measured[:,:n]-target)**2)
        residue=np.sum(abs(measured[:,n:])**2)
        projected+=err;oob+=residue;tail_sum+=np.sum(tails)
        numerator+=err+residue+np.sum(tails);denominator+=np.sum(abs(target)**2)
    g=GEOMETRIES['nominal']
    return dict(source=parent,seed=seed,calls=calls,streams=streams,filters=1+int(extra_filter),
                output_filter_padding_teeth=padding,rolloff_teeth=roll,extra_amplifier_bias_db=bias_increment_db,
                area_mm2=base['area_mm2']+extra_filter*g.filter_site_mm2*g.routing_multiplier,
                native_rms=sqrt(projected/denominator),full_field_rms=sqrt(numerator/denominator),
                off_native_rms=sqrt(oob/denominator),outside_packet_rms=sqrt(tail_sum/denominator),
                min_local_projected_gain_db=[min(group) for group in gains],core_fj_mac=cost.tolist())


if __name__=='__main__':
    finish=datetime.fromisoformat(json.loads((HERE.parents[1]/'campaign.json').read_text())['deadline_utc']).timestamp()
    log=HERE/'physical-port.jsonl'
    completed=set()
    if log.exists():
        for line in log.read_text().splitlines():
            a=json.loads(line);completed.add((a['source'],a['filters'],a['output_filter_padding_teeth']))
    for fn in ('two-tone-check-001.json','two-tone-check-006.json','two-tone-001.json'):
        for pad in (2.,.5,6.,12.):
            for extra in (False,True):
                if (fn,1+int(extra),pad) in completed:continue
                if time.time()>=finish-20:raise SystemExit
                row=evaluate(fn,extra,pad,12)
                row['finished_unix']=time.time()
                with log.open('a') as fp:print(json.dumps(row,allow_nan=False),file=fp)
