"""Domain profiles that suppress unwanted DFG idlers before they enter a register.

The profile is fixed for a rail chart. All target matrices retain completely
independent optical pump coefficients. A shape is represented as a signed
fraction of the maximal first harmonic of the local QPM grating. Negative
weights use a half-period phase flip rather than an active phase shifter.
"""
import json,math,sys,time
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from tile_packet import HERE
from rail_codes import inventory
sys.path.insert(0,str(HERE.parent/'material'))
from aperture import Coupon,strength,walks,cold
from material_tile import ModalCoupon


def pairs(offsets,k):
    m=len(offsets);x=np.array(offsets)[:,None]+np.arange(k);g=(np.arange(m)[:,None]+x)%m;f=x.ravel();G=g.ravel()
    native=np.array([(a,b) for a in f for b in range(k)]);spur=[]
    # Native programs drive each pump f_target+r_target once in a one-shot
    # group. Every other input in that group also interacts with that pump.
    for j,gp in enumerate(G):
        for r in range(k):
            pump=f[j]+r
            for fp in f[G==gp]:
                rr=pump-fp
                if rr<0 or rr>=k:spur.append((fp,rr))
    return native,np.array(spur),int(np.max(f))


def dataset(offsets,k,pitch):
    inn,sp,F=pairs(offsets,k);return inn,sp,F


def trial(arrays,k,pitch,coupon,weight,ridge,sites,m):
    inn,sp,F=arrays;d=ModalCoupon(**coupon);tp,ti=walks(d);S=sites
    def mat(p):
        freq=(tp*(p[:,0]-F/2)+(tp-ti)*(p[:,1]-(k-1)/2))*pitch/1000
        z=(np.arange(S)+.5)/S-.5
        return np.exp(-2j*np.pi*freq[:,None]*z)*np.sinc(freq[:,None]/S)/S
    # The static grating remains symmetric to avoid extra programmed chirp.
    A=mat(inn);B=mat(sp);a=(A[:,:S//2]+A[:,S//2:][:,::-1]).real;b=(B[:,:S//2]+B[:,S//2:][:,::-1]).real
    ab=a.T@a/len(a)+weight*b.T@b/max(1,len(b))+np.eye(S//2)*ridge
    x=solve(ab,a.mean(axis=0),assume_a='pos');x/=max(1.,max(abs(x)));u=np.r_[x,x[::-1]]
    def score(g):
        native=A@g;spur=B@g;floor=float(np.min(abs(native)));meaninv=float(np.mean(1/np.maximum(abs(native)**2,1e-12)))
        cold_db,_=cold(d);eta=strength(d,pitch)*10**(-m*cold_db/10)/meaninv
        # The desired pump program compensates its own local coupling. A
        # selected-column ratio is reported separately from suppression alone.
        return dict(floor=floor,native_rms=float(np.sqrt(np.mean(abs(native)**2))),harmonic_inverse=meaninv,effective_slope=eta,
                    exterior_to_native_path_field=float(np.linalg.norm(spur)/max(1e-20,np.linalg.norm(native))),mean_spur_amplitude=float(np.sqrt(np.mean(abs(spur)**2))))
    return dict(profile=u.tolist(),apodized=score(u),uniform=score(np.ones(S)),coupon=coupon,stopweight=weight,ridge=ridge,sites=S)


def main():
    geoms=list(map(json.loads,(HERE.parent/'intermodal/geometries.jsonl').open()));keys=[]
    for i,r in enumerate(geoms):
        for rev in (0,1):
            ngp=r['ng_high'];ngs=r['ng_idler'] if rev else r['ng_signal'];ngi=r['ng_signal'] if rev else r['ng_idler'];ratio=abs((ngp-ngs)/(ngp-ngi))
            if abs(ngp-ngi)>.04 and r['eta_sfg_lossless_Wcm2']>12:keys.append((ratio,i,rev))
    index=[x for x in sorted(keys)[:10:2]]+[x for x in sorted(keys,key=lambda a:-abs(geoms[a[1]]['ng_high']-(geoms[a[1]]['ng_signal'] if a[2] else geoms[a[1]]['ng_idler']))/(.1+a[0]))[:10:3]]
    allout=[];best={};codes=[(100.,5,[0,9,21,2,14,23,7,16]),(100.,4,[0,11,2,13,4,15,6,9]),(200.,3,[0,2,5,7,0,2,5,7]),(25.,8,[p*15 for p in range(8)])]
    for pitch,k,off in codes:
        arrays=dataset(off,k,pitch);n=k*8;scores={}
        for ratio,idx,rev in index:
            r=geoms[idx];ngp=r['ng_high'];ngs=r['ng_idler'] if rev else r['ng_signal'];ngi=r['ng_signal'] if rev else r['ng_idler']
            for L in [4.,8.,12.,16.,20.,28.,36.]:
                cup=dict(length_mm=L,segments=1,native_db_cm=.5,high_db_cm=1.,reset_native_db=.12,reset_high_db=.18,eta=.65*r['eta_sfg_lossless_Wcm2'],ng_high=ngp,ng_signal=ngs,ng_idler=ngi,native_mux_db=.1)
                for w in [.4,2.,8.,32.]:
                    z=trial(arrays,k,pitch,cup,w,1e-4,12,8);z.update(m=8,k=k,pitch=pitch,offsets=off,geometry_index=idx,reverse=rev)
                    a=z['apodized'];e=a['effective_slope'];spur=a['exterior_to_native_path_field'];u=z['uniform'];
                    z['score']=1/max(e,1e-12)+80*spur**2;z['serial_index']=len(allout);allout.append(z)
                    for metric,score in [('balanced',z['score']),('aggressive-stop',1/max(e,1e-12)+600*spur**2),('slope',1/max(e,1e-12)),('uniform',1/max(u['effective_slope'],1e-12)+80*u['exterior_to_native_path_field']**2)]:
                        key=f'{pitch}GHz K{k} {metric}'
                        if key not in best or score<best[key][0]:best[key]=(score,z)
    import gzip
    with gzip.open(HERE/'domain-profile-search.jsonl.gz','wt') as f:
        for z in allout:f.write(json.dumps(z,separators=(',',':'))+'\n')
    (HERE/'domain-profile-best.json').write_text(json.dumps(dict(trials=len(allout),best=best),indent=1,allow_nan=False))
if __name__=='__main__':main()
