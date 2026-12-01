"""Read the authors' modeled effective indices in Yang et al., Fig. 1(e)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["pdftoppm","-f","3","-l","3","-scale-to","5200","-png",
                        sys.argv[1],str(root / "yang")],check=True)
        image = np.asarray(Image.open(next(root.glob("yang-*.png")))).astype(np.int16)
        # Frame spans 1.50 to 1.60 um along the common plotted FH axis. In the
        # vertical coordinate, 927.5 and 1133.0 pixels are n_eff=2.0 and 1.8.
        x = np.arange(2528,3264)
        wavelength = 1.50 + 0.10*(x-2513)/766
        traces = []
        for channel,ylo,yhi in ((0,795,860),(2,1050,1170)):
            crop = image[ylo:yhi,x]
            stroke = crop[:,:,channel] - crop[:,:,2-channel] > 60
            position = (stroke*np.arange(ylo,yhi)[:,None]).sum(axis=0)/stroke.sum(axis=0)
            traces.append(2.0-(position-927.5)/1027.5)
        fits=[]
        for halfwidth in (0.014,0.022,0.031,0.039):
            use = abs(wavelength-1.56) < halfwidth
            # n_g = n_eff - lambda*d(n_eff)/d(lambda). For SH the x-axis
            # is 2*lambda_SH, so the factor of 2 cancels in the product.
            nh,nf = [np.polyfit(wavelength[use],d[use],1)[1] for d in traces]
            fits.append(dict(halfwidth_um=halfwidth,ng_high=float(nh),ng_native=float(nf),
                             high_minus_native=float(nh-nf)))
        print(json.dumps(dict(source="https://arxiv.org/pdf/2407.09464",
            figure="1(e), simulated TM00 effective indices for the experimental geometry",
            windows=fits),indent=2))


if __name__=="__main__":
    main()
