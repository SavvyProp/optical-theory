"""Four one-arm 770 nm coils with separate curved interlayer pickups and bridge fanouts.

Independent lower and upper paths are checked on their own layers. A straight
external active-to-passive connector may replace a length of the local spiral
up to its group delay. The result assumes equal group index on both delay layers.
"""
import json
import math

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from delays import HERE


def bridge_spiral(length=226.77, radius=1., pitch=.015, tracks=4, edge=.05):
    rail_pitch=pitch+.00012
    a=(tracks*rail_pitch+.0005)/(2*np.pi)
    r_min=radius+.003
    def pos(i,t):
        r=r_min+i*rail_pitch+a*t
        return np.stack([r*np.cos(t),r*np.sin(t)],axis=-1)
    def direction(i,t):
        r=r_min+i*rail_pitch+a*t
        u=np.array([a*np.cos(t)-r*np.sin(t),a*np.sin(t)+r*np.cos(t)])
        return u/np.linalg.norm(u)
    def integral(i,t):
        r=r_min+i*rail_pitch+a*t
        return .5*(r*np.hypot(r,a)+a*a*np.arcsinh(r/a))/a

    def endpoints(i,outer,inner):
        # Rotate the entire winding so its incoming tangents are approximately horizontal.
        angle=outer+np.pi/2;ca=np.cos(angle);sa=np.sin(angle)
        rot=np.array([[ca,-sa],[sa,ca]])
        start=pos(i,outer)@rot;forward=direction(i,outer)@rot
        half=r_min+(tracks-1)*rail_pitch+a*outer+.025
        inlet_length=(half-start[0])/forward[0]
        inlet=start+inlet_length*forward
        end=pos(i,inner)@rot; tangent=-direction(i,inner)@rot
        left=np.array([-tangent[1],tangent[0]])
        # A broad bend turns the inherited incident tangent towards the tile edge.
        cen=end+radius*left
        base=end-cen
        endpoint=cen+np.array([-base[1],base[0]])
        exit_dir=left
        # First outward intersection with the enclosing square.
        extension=min((np.sign(u)*half-x)/u for x,u in zip(endpoint,exit_dir) if abs(u)>1e-12)
        return dict(half=half,inlet=inlet,inlet_length=inlet_length,rot=rot,turn_center=cen,
                    turn_start_radius=base,upper_end=endpoint+extension*exit_dir,
                    upper_straight=extension)
    def parts(i,T,t):
        f=endpoints(i,T,t)
        low=integral(i,T)-integral(i,t)+f['inlet_length']
        high=np.pi*radius/2+f['upper_straight']
        return low,high
    outer=brentq(lambda T:sum(parts(0,T,0.))-length,25.,240.)
    low=[];high=[];records=[]
    for i in range(tracks):
        if i==0:
            t=0.
        else:
            t=brentq(lambda x:sum(parts(i,outer,x))-length,0.,6*np.pi)
        f=endpoints(i,outer,t)
        if f['upper_straight']<0:raise ValueError('Square omits the selected bridge turn')
        n=math.ceil((outer-t)/(2*np.pi)*1800)
        tt=np.linspace(outer,t,n+1)
        lpath=np.vstack([f['inlet'],pos(i,tt)@f['rot']])
        # Sample the inlet line to validate inter-lane aperture spacing.
        lpath=np.vstack([np.linspace(lpath[0],lpath[1],230)[:-1],lpath[1:]])
        al=np.linspace(0.,np.pi/2,450)
        c=np.cos(al);s=np.sin(al);v=f['turn_start_radius']
        turn=f['turn_center']+np.stack([v[0]*c-v[1]*s,v[0]*s+v[1]*c],axis=-1)
        hpath=np.vstack([turn[:-1],np.linspace(turn[-1],f['upper_end'],450)])
        ll,ul=parts(i,outer,t)
        records.append(dict(lower_mm=ll,upper_mm=ul,total_mm=ll+ul,lower_end_angle_rad=t,
                lower_minimum_bend_mm=(lambda r:(r*r+a*a)**1.5/(r*r+2*a*a))(r_min+i*rail_pitch+a*t),
                input_mm=lpath[0].tolist(),interlayer_transition_mm=lpath[-1].tolist(),output_mm=hpath[-1].tolist()))
        low.append(lpath);high.append(hpath)
    def closest(paths):
        best=1e5
        for j,p in enumerate(paths):
            tree=cKDTree(p)
            for q in paths[j+1:]:
                ds,idx=tree.query(q,k=1)
                select=ds<ds.min()+.02
                for k in (-1,0):
                    jj=np.clip(idx[select]+k,0,len(p)-2)
                    v=p[jj+1]-p[jj];w=q[select]-p[jj]
                    denom=(v*v).sum(axis=1)
                    ratio=np.divide((v*w).sum(axis=1),denom,out=np.zeros_like(denom),where=denom>1.e-20)
                    diff=w-v*np.clip(ratio,0,1)[:,None]
                    best=min(best,np.sqrt((diff*diff).sum(axis=1).min()))
        return best
    bound=max(float(abs(p).max()) for p in low+high)
    if bound>f['half']+1e-8:raise ValueError((bound, f['half']))
    tile=2*(f['half']+edge)
    s0=closest(low);s1=closest(high)
    if min(s0,s1)<pitch-1e-6:
        raise ValueError('Insufficient centerline clearance between adjacent bridges or coil lanes')
    measured=[float(np.linalg.norm(np.diff(lo,axis=0),axis=1).sum()+np.linalg.norm(np.diff(hi,axis=0),axis=1).sum()) for lo,hi in zip(low,high)]
    if max(abs(v-length) for v in measured)>0.00020:
        raise ValueError('Length mismatch at chosen geometric sample density')
    return dict(tile_width_and_height_mm=tile,area_mm2=tile**2,nominal_pitch_um=1000*pitch,
                sampled_centerline_lengths_mm=measured,
                min_center_spacing_lower_um=1000*s0,min_center_spacing_upper_um=1000*s1,
                exact_target_each_mm=length,port_coordinates_relative_to_tile_center=True,
                radius_mm=radius,outer_turns=outer/(2*np.pi),rails=records),low,high


if __name__=='__main__':
    res,_,_=bridge_spiral()
    (HERE/'bridge.json').write_text(json.dumps(res,indent=2)+'\n')
    print({k:v for k,v in res.items() if k!='rails'})
