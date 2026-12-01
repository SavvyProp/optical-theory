"""Quantify an independently measured 2D SFG intensity surface on the native chart.

Shi et al., Light Sci. Appl. (2024), supplementary Fig. S5. Provide the original
published PDF. The figure overlays each laser's individual SHG stripe as well as
the desired two-laser ridge. Record both the raw and stripe-subtracted readings.
Intensity uncertainties are absolute normalized plotted ordinates. Phase, facet
loss, and terahertz multi-tone high-pump response remain unaudited.
"""
import argparse,json,subprocess,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from phase_aperture import HERE,geometry

def intensity_map(pdf):
    with tempfile.TemporaryDirectory() as w:
        stem=str(Path(w)/'fig-s5');scale=4
        subprocess.run(['pdftoppm','-f','4','-l','4','-scale-to',str(1300*scale),'-singlefile','-png',pdf,stem],check=True)
        img=np.asarray(Image.open(stem+'.png')).astype(float)
    # Raster calibration referenced to a 1300-pixel-high page. X wavelength
    # ticks 1500,1600 nm at 379 and 581; Y ticks at 323 and 166.
    # Keep the interior away from both black axis traces.
    x0,y0=380*scale,119*scale;x1,y1=641*scale,353*scale
    lut=img[y0:y1,655*scale:663*scale].mean(axis=1)
    lut_ordinate=(353*scale-np.arange(y0,y1))/(235*scale)
    bitmap=img[y0:y1,x0:x1]
    _,idx=cKDTree(lut).query(bitmap.reshape(-1,3))
    val=lut_ordinate[idx].reshape(bitmap.shape[:2]);val-=val.min()
    # Estimate the individual-pump stripes only from the off-diagonal,
    # far-from-sum-frequency region of that same row or column.
    vertical=np.quantile(val,.20,axis=0);horizontal=np.quantile(val,.20,axis=1)
    corrected=np.maximum(val-vertical-horizontal[:,None],0)
    def lam(x,y,fix):
        ix=scale*(379+(x-1500)*2.02)-x0
        iy=scale*(323-(y-1500)*1.57)-y0
        ix,iy=np.broadcast_arrays(ix,iy)
        return map_coordinates(corrected if fix else val,[iy,ix],order=1,mode='nearest')
    return lam

def analyse(pdf):
    raw=intensity_map(pdf);speed=299792.458
    f,_,_=geometry('crt');d=f-f.mean();out=[]
    for fix in (False,True):
        zg=np.linspace(1548,1557,721)
        # Select peak of the cross term near degeneracy on that device.
        yy=raw(zg,zg,fix);ip=np.argmax(yy);ref=zg[ip];scale=yy[ip]
        v=np.linspace(-2.,2.,1001)
        # Move the two telecom seeds together around an asymmetric pair at a
        # fixed sum. This removes the single-laser stripes from bandwidth.
        off=.9
        x=speed/(speed/ref+off+v/2);y=speed/(speed/ref-off+v/2)
        tr=raw(x,y,fix);mid=np.argmax(tr);thr=tr[mid]/2
        l=mid-np.flatnonzero(tr[:mid+1][::-1]<thr)[0];r=mid+np.flatnonzero(tr[mid:]<thr)[0]
        fwhm=v[r]-v[l]
        for pitch in (12.5,25.,40.,50.):
            lam=speed/(speed/ref+d*pitch/1000)
            I=raw(lam[:,None],lam[None,:],fix)/scale
            v2={str(err):float(np.mean(1/np.maximum(.002,I+err))) for err in (-.01,0.,.01)}
            peak_s=46.15*.25**2*pitch/2000
            groups={}
            if fix:
                for chart in ('crt','contiguous'):
                    grid,_,lanes=geometry(chart);off=grid-grid.mean()
                    opts=np.linspace(-.70,.70,57)
                    # A single static thermal setting per physical output site.
                    # A shift of both fundamental frequencies models a detuning
                    # of its nonlinear ridge within this near-degenerate band.
                    for grid_offset in ('common','site'):
                        chosen=[];assigned=np.zeros((64,64))
                        for group in (range(8) if grid_offset=='site' else [None]):
                            rows=lanes==group if group is not None else np.ones(64,bool)
                            costs=[];maps=[]
                            for dd in opts:
                                l=speed/(speed/ref+off*pitch/1000+dd)
                                mat=raw(l[rows,None],l[None,:],fix)/scale
                                maps.append(mat);costs.append(np.mean(1/np.maximum(.002,mat)))
                            j=np.argmin(costs);assigned[rows]=maps[j];chosen.append(float(opts[j]))
                        groups[chart+'-'+grid_offset]=dict(offset_FH_thz=chosen,
                            inverse_equal_pump=float(np.mean(1/np.maximum(.002,assigned))),
                            below_minus_20db=int(np.sum(assigned<.01)))
            out.append(dict(pitch_ghz=pitch,background_subtracted=fix,diag_peak_fh_nm=ref,
                    sum_fwhm_thz=fwhm,equivalent_uniform_walk_ps=.88589/fwhm,
                    single_arm_pair_peak_slope_per_pj=peak_s,below_minus_20db=int(np.sum(I<.01)),
                    equal_weight_inverse_pump=v2,effective_slope_per_pj=peak_s/v2['0.0'],
                    ordinate_bracket_slope=[peak_s/v2['-0.01'],peak_s/v2['0.01']],temperature_centering=groups))
    return dict(paper='https://www.nature.com/articles/s41377-024-01645-5',supplement='https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11450222/supplementaryFiles',
        measured_peak_shg_per_Wcm2=46.15,peak_coupon_length_mm=2.5,
        surface_coupon_length_mm=None,surface_length_note='The S5 caption gives the scanned wavelength region and method but does not specify guide length. The SPDC demonstration uses 3.3 mm.',
        raw_floor=.002,rows=out)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('pdf');b=ap.parse_args();out=analyse(b.pdf)
    (HERE/'layer-measurement.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in out['rows']:print(r['background_subtracted'],r['pitch_ghz'],r['sum_fwhm_thz'],r['below_minus_20db'],r['effective_slope_per_pj'])
