"""Digitize *only the measured curve* in Tripathi et al., arXiv:2608.20619v1, Fig 4(c).

Run this on the original PDF. It extracts numerical pump-aperture sensitivities,
without reproducing the figure in this repository. Calibration is specified at
a 1250-pixel-high page, then the figure is rendered at 5000 pixels. Curves yield
intensity only. All off-diagonal frequency-plane extensions are estimates.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,json,subprocess
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from phase_aperture import HERE,geometry,chirp_choice,optimize_phase,piecewise_H,chirped,cost

def figure(pdf):
    with TemporaryDirectory() as work:
        stem=str(Path(work)/'fig4')
        subprocess.run(['pdftoppm','-f','7','-l','7','-scale-to','5000','-singlefile','-png',pdf,stem],check=True)
        buf=np.asarray(Image.open(stem+'.png')).astype(float)
    z=4
    # Axis calibration: horizontal ticks 1530..1560 nm at pixels
    # 576.1..834.0; vertical 0 at 265.5 and 1 at 109.3.
    x0,x1,y0,y1=576.1,834.0,265.5,109.3
    lo=int(x0*z);hi=int(x1*z)+1
    sub=buf[100*z:267*z,lo:hi]
    green=(sub[:,:,0]+18<sub[:,:,1])&(sub[:,:,2]+18<sub[:,:,1])
    ans=[]
    for j in range(hi-lo):
        pix=np.flatnonzero(green[:,j])
        if len(pix):ans.append(((lo+j)/z,np.median(pix)/z+100))
    x,y=np.asarray(ans).T
    lam=1530+(x-x0)*30/(x1-x0)
    eta=(y0-y)/(y0-y1)
    eta/=max(eta)
    peak=int(np.argmax(eta));hot=lam[peak]
    right_ix=peak+np.flatnonzero(eta[peak:]<.5)[0]
    left_ix=np.flatnonzero(eta[:peak]<.5)[-1]
    left=np.interp(.5,eta[left_ix:left_ix+2],lam[left_ix:left_ix+2])
    right=np.interp(.5,eta[right_ix-1:right_ix+1][::-1],lam[right_ix-1:right_ix+1][::-1])
    c=299792.458 # THz*nm
    tau=.442946/(c/left-c/right)
    return lam,eta,hot,tau,(float(left),float(right))

def measured(lam,eta,hot,tau,pitch,center,drift,amp_err=.008,gdd=.004):
    n,_,lanes=geometry('crt')
    offsets=np.arange(-.75,.751,.025)
    # A 2.1cm fabricated device is shared by the eight sequential masks of
    # its guide. Independent static per-guide temperature offsets are permitted
    # only on candidates explicitly labeled "per-guide".
    x=n[None,:];y=n[:,None]
    fc=(x.min()+x.max())/2; rc=(y.min()+y.max())/2
    s=(x-fc)*pitch/1000;i=(y-rc)*pitch/1000
    # The SHG ridge is measured along s=i (same pump sum frequency). Equal
    # wavelength modes permit a second-order correction from the published GVD.
    match=(s+i)/2 + np.pi*gdd*((s-i)/2)**2/(2*tau)
    Ip=PchipInterpolator(lam,eta,extrapolate=False)
    def intensity(offset):
        wl=299792.458/(299792.458/hot+match+offset+drift)
        return np.asarray(Ip(wl))
    def choose_and_evaluate():
        result=np.zeros((64,64)); used=[]
        available=np.stack([intensity(v) for v in offsets])
        for lane in (range(8) if center=='per-guide' else (None,)):
            ix=lanes==lane if lane is not None else np.ones(64,bool)
            if center=='nominal':j=len(offsets)//2
            else:
                v=available[:,ix]
                vals=np.mean(1/np.maximum(v,.00025),axis=(1,2))
                vals[~np.all(np.isfinite(v),axis=(1,2))]=np.inf
                j=np.argmin(vals)
            result[ix]=available[j,ix];used.append(float(offsets[j]))
        return result,used
    I,used=choose_and_evaluate()
    ok=np.isfinite(I)
    if not np.all(ok): return dict(center=center,covered_fraction=float(np.mean(ok)),offsets_thz=used)
    # Near-zero plotted ordinates carry large relative uncertainty. Quoting
    # inverse-power bracket, including a favorable floor, makes it explicit.
    return dict(center=center,covered_fraction=1.,offsets_FH_thz=used,
        average_uncompensated_intensity=float(np.mean(I)),min_sampled_intensity=float(np.min(I)),
        below_minus_20db_entries=int(np.sum(I<.01)),
        inverse_equal_weight_favorable=float(np.mean(1/np.maximum(.00025,I+amp_err))),
        inverse_equal_weight_mid=float(np.mean(1/np.maximum(.00025,I))),
        inverse_equal_weight_unfavorable=float(np.mean(1/np.maximum(.00025,I-amp_err))))

def main(pdf):
    lam,I,peak,tau,hw=figure(pdf);rows=[]
    for pitch in (12.5,25.,40.,50.):
        for mode in ('nominal','shared','per-guide'):
            r=measured(lam,I,peak,tau,pitch,mode,drift=0)
            r['pitch_ghz']=pitch
            if 'inverse_equal_weight_mid' in r:
                T=1000/pitch
                # Two arms share the incident pump. Degenerate SHG and its
                # reciprocal parametric exponent use the same power coefficient.
                peak_s=18.5/(2*T)
                r['balanced_peak_slope_per_pj']=peak_s
                r['effective_balanced_slope_mid']=peak_s/r['inverse_equal_weight_mid']
                r['effective_balanced_slope_favorable']=peak_s/r['inverse_equal_weight_favorable']
                r['effective_balanced_slope_unfavorable']=peak_s/r['inverse_equal_weight_unfavorable']
            rows.append(r)
    v=dict(primary='https://arxiv.org/html/2608.20619v1',fig='4c diagonal SHG, raster digitized',
           peak_fh_wavelength_nm=float(peak),half_max_wavelength_nm=hw,
           central_lobe_equivalent_walkoff_ps=tau,intrinsic_shg_per_watt=18.5,low_gdd_ps2=.004,
           measured_grating=True,intensity_y_uncertainty=.008,rows=rows)
    with (HERE/'type0-measurement.json').open('w') as dst:json.dump(v,dst,indent=2)
    print('FH peak, half max, lobe-equivalent ps:',peak,hw,tau)
    for r in rows:
        if r['center'] in ('nominal','per-guide'):print(r['pitch_ghz'],r['center'],r.get('inverse_equal_weight_mid'),r.get('effective_balanced_slope_mid'))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('pdf');a=ap.parse_args();main(a.pdf)
