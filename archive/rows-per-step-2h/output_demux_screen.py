"""Separate the physical destination gates' RF, footprint and field changes."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from output_clock import natural_output_ports
from output_natural import finite_source
from output_optics import OutputSettings,output_preemphasis

HERE=Path(__file__).resolve().parent


def main():
    rows=[]
    fs=512
    for R,release in ((2,1.5),(4,1.625)):
        x,_,_=finite_source(43122,R,2.5,release,fs)
        s=OutputSettings(fold=R,router='natural',slot_ps=145.)
        x=x[...,fs:-fs]*output_preemphasis(s)[None,:,None,None,None]
        base,d0=natural_output_ports(x,s,fs,6700.,3.)
        for mm in (3.,4.5,6.,7.5,9.,12.,15.,18.):
            for width in (43.,45.,48.,53.6666666667,60.,70.):
                op=replace(s,destination_mm=mm,destination_width_ps=width,
                           destination_guide_db_cm=.2)
                z,d=natural_output_ports(x,op,fs,6700.,3.)
                # All switch lengths here have a separate propagation ledger.
                # Compare gated field shapes at matched static optical loss.
                word=slice(fs,2*fs)
                delta=np.linalg.norm(z[...,word]-base[...,word])/np.linalg.norm(base[...,word])
                gain=np.vdot(base[...,word],z[...,word])/np.linalg.norm(base[...,word])**2
                rows.append(dict(fold=R,slot_ps=145.,return_shutter_mm=3.,destination_mm=mm,
                    destination_width_ps=width,matched_loss_native_change_rms=float(delta),
                    native_gain_change_db=float(20*np.log10(abs(gain))),**d))
    (HERE/'output_demux_screen.json').write_text(json.dumps(rows,indent=1)+'\n')

if __name__=='__main__':
    main()
