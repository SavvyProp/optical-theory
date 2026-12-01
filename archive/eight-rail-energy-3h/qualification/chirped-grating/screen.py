"""Screen uniformly and linearly chirped gratings on all 132 by 132 comb pairs."""
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CARD_FILE = HERE.parents[1]/"materials/cards.json"
CARDS = ("narrow_ridge_model","narrow_ridge_moderate_loss","reference_low_loss_fig2_gvd",
         "reference_moderate_loss_fig2_gvd","kumar_measured_loss_fig2_gvd")


def evaluate(card):
    z,w=np.polynomial.legendre.leggauss(40)
    z,w=(z+1)/2,w/2
    signal,partial=(2*np.pi*(np.arange(132)-65.5)*.024)[None,:],(2*np.pi*(np.arange(132)-65.5)*.024)[:,None]
    mismatch=((card["ng_high"]-card["ng_signal"])*signal+(card["ng_high"]-card["ng_idler"])*partial)/.299792458
    mismatch+=.5e-6*(card["beta2_high_ps2_km"]*(signal+partial)**2
                      -card["beta2_signal_ps2_km"]*signal**2-card["beta2_idler_ps2_km"]*partial**2)
    detunings=np.linspace(mismatch.min(),mismatch.max(),801)
    s,i,p=(np.log(10)/200*card[k] for k in ("native_signal_db_cm","native_idler_db_cm","high_db_cm"))
    visits=np.arange(66)
    for length in (.22,.30,.45,.60,.70,.85,1.,1.15,1.30,1.50,1.70,2.,2.40,2.8,3.2):
        walk=np.exp(-1j*length*detunings[:,None]*(z-.5))
        loss=np.exp(-length*(z*(s+p)+(1-z)*i))
        stored=np.mean(np.exp(2*length*(s*visits+i*(65-visits))))
        for sweep in (0,4,8,12,16,20,24,30,36):
            phase=.5*length*sweep*z*(z-1)
            aperture=abs(walk@(w*loss*np.exp(-1j*phase)))**2
            pairs=np.interp(mismatch,detunings,aperture)
            scale=card["eta_norm_sfg_w_inv_cm2"]*(length/10)**2/(4*(1000/24))
            yield dict(length_mm=length,sweep_rad_mm=sweep,min_pair_power=float(pairs.min()),
                       center_power=float(aperture[np.argmin(abs(detunings))]),
                       inverse_dense_slope_pj=np.mean(1/np.maximum(pairs,1e-18))*stored/scale)


if __name__=="__main__":
    cards=json.loads(CARD_FILE.read_text())
    rows=[dict(card=key,**item) for key in CARDS for item in evaluate(cards[key])]
    with (HERE/"screen.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for card in CARDS:
        selected=[r for r in rows if r["card"]==card]
        for key in (False,True):
            best=min((r for r in selected if bool(r["sweep_rad_mm"])==key),key=lambda r:r["inverse_dense_slope_pj"])
            print(best)
