"""Opposite nonlinear-index sections with pump-phase reversal maintain the desired FWM exchange.

A sign-selective cascaded effective Kerr response is a hypothesis. The model
requires the sign and magnitude of all relevant self/cross-phase tensors and
the desired four-wave coupling, over both pump and native windows. Loss in the
native modes is charged through eight visits. The two working high/reference
fields pay their own return losses and distortions. Other phase-matched
quartets, harmonic leakage and the physical four-mode adapters remain open.
"""
import json
from bs_fwm import trial,mix,norms,rate,geometry,rows,PHOTON,SOA,SOURCE,HERE,np

def echo(sections,mismatch,pump_db=0):
    fractions={1:[1],2:[.5,-.5],3:[.25,-.5,.25]}[sections]
    def nonlinear(s,i,p,r,gamma,steps,kerr):
        for j,d in enumerate(fractions):
            # A broadband pi phase on the programmed weight field compensates
            # the sign of the desired exchange but leaves the Kerr sign reversed.
            flip=-1 if d<0 else 1
            s,i,p,r=mix(s,i,flip*p,r,gamma*d,max(2,int(steps*abs(d))),kerr*(1+mismatch if d<0 else 1))
            p*=flip
            if j+1<len(fractions):
                amp=10**(-pump_db/20);p*=amp;r*=amp
        return s,i,p,r
    return nonlinear

def panel():
    for epi in (1.,3.,8.1923):
        for sec in (2,3):
            for mis,db in ((0.,0.),(.05,.10),(.15,.25),(.30,.25)):
                for load in ('ordinary','ones'):
                    d=trial(epi=epi,db=29.,bright=180000,load=load,kerr=1.,mixer=echo(sec,mis,db),
                        extra_visit_db=db*(sec-1),steps=32)
                    yield dict(sections=sec,mismatch=mis,loss_between_sections_db=db,**d)

if __name__=='__main__':
    with (HERE/'kerr-echo.jsonl').open('w') as out:
        for r in panel():out.write(json.dumps(r,allow_nan=False)+'\n');out.flush()
