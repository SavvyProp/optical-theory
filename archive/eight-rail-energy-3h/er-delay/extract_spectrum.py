"""Reproduce Chen et al. Fig. 2b center points from arXiv:2101.06994 (p2, Poppler 420 dpi)."""
import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image


def extract(png):
    im=np.asarray(Image.open(png).convert('RGB'),dtype=np.int16)
    for nm in range(1520,1572,2):
        x=round(2001.5+(nm-1520)*(2466.-2001.5)/50)
        pix=im[2450:2855,x-3:x+4]
        r,g,b=pix.transpose(2,0,1)
        ys=np.nonzero((b-r>90)&(r<105)&(g<170))[0]
        if len(ys)<6:raise ValueError(f'No Fig. 2b marker at {nm} nm')
        center=2450+(ys.min()+ys.max())/2
        gain=(2846.-center)*6/(2846.-2472.)
        yield nm,round(gain,3),round(gain-1.,3)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('png',type=Path);p.add_argument('csv',type=Path)
    a=p.parse_args()
    with a.csv.open('w',newline='') as out:
        w=csv.writer(out,lineterminator='\n');w.writerow(['wavelength_nm','on_off_db','net_db_assuming_1db_off_loss']);w.writerows(extract(a.png))
