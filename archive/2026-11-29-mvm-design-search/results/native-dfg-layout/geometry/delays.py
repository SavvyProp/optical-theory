"""Finite-radius parallel optical delay tracks. All lengths are in millimetres."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.spatial import cKDTree


HERE=Path(__file__).resolve().parent


def double_spiral(length, tracks=4, pitch=.015, radius=1., turn_radius=None,
                  edge=.050, lead=None, spacing_guard=.0005, samples_per_turn=1600,
                  verify=False):
    """Two exterior ports on opposite sides, connected by a symmetric planar S.

    The central radius is twice the S bend radius. The opposite winding of the
    two arms makes the signed curvature integral zero: exact parallel tracks on
    either side have equal arclength. Nonadjacent turns get a spacing guard.
    """
    offset_max=(tracks-1)*pitch/2
    min_central=radius if turn_radius is None else turn_radius
    core=max(2*(min_central+offset_max+.0005), radius+offset_max+.002)
    ramp=math.pi/15
    scale=(tracks*pitch+spacing_guard)/(math.pi-ramp/2)

    def polar(t):
        t=np.asarray(t)
        tc=np.minimum(t,ramp)
        r=core+scale*((tc-ramp/np.pi*np.sin(np.pi*tc/ramp))/2+np.maximum(t-ramp,0))
        dr=scale*(1-np.cos(np.pi*tc/ramp))/2
        d2r=np.where(t<ramp,scale*np.pi/(2*ramp)*np.sin(np.pi*tc/ramp),0.)
        return r,dr,d2r

    def lead_for(theta):
        if lead is not None:
            return lead
        radius_at_end=float(polar(theta)[0])
        return radius_at_end+offset_max+.025

    def exact(theta):
        def speed(t):
            r,dr,_=polar(t)
            return float(np.hypot(r,dr))
        return 2*quad(speed,0,theta,points=[ramp] if theta>ramp else [],epsabs=1e-10)[0]+np.pi*core+2*lead_for(theta)
    theta=brentq(lambda t:exact(t)-length,0.,length/core)
    lead=lead_for(theta)
    t=np.linspace(0,theta,math.ceil(theta*samples_per_turn/(2*np.pi))+1)
    r,dr,d2r=polar(t)
    cost=np.cos(t); sint=np.sin(t)
    arm=np.stack([r*cost,r*sint],axis=1)
    unit=np.stack([dr*cost-r*sint,dr*sint+r*cost],axis=1)
    unit/=np.linalg.norm(unit,axis=1)[:,None]
    # Incoming spiral reverses its winding, entering at +core pointed downwards.
    # Lower semicircle then upper semicircle give the outgoing -core tangent.
    phi=np.linspace(0,np.pi,samples_per_turn//2+1)
    c,s=np.cos(phi),np.sin(phi)
    lower=core/2*np.stack([1+c,-s],axis=1)
    upper=core/2*np.stack([-1+c,s],axis=1)
    t1=np.stack([-s,-c],axis=1)
    t2=np.stack([-s,c],axis=1)
    straight=np.linspace(lead,0,max(2,math.ceil(lead/.01)+1))
    in_lead=arm[-1]+straight[:,None]*unit[-1]
    out_lead=-arm[-1]-straight[::-1,None]*unit[-1]
    center=np.vstack([in_lead[:-1],arm[::-1][:-1],lower[:-1],upper[:-1],-arm[:-1],out_lead])
    tangent=np.vstack([np.tile(-unit[-1],(len(straight)-1,1)),-unit[::-1][:-1],t1[:-1],t2[:-1],
                       -unit[:-1],np.tile(-unit[-1],(len(straight),1))])
    normal=np.stack([-tangent[:,1],tangent[:,0]],axis=1)
    # Rotate so both port bundles leave horizontally.
    a=math.atan2(tangent[-1,1],tangent[-1,0]);cr=math.cos(a);sr=math.sin(a)
    rot=np.array([[cr,-sr],[sr,cr]])
    paths=np.array([(center+v*normal)@rot for v in (np.arange(tracks)-(tracks-1)/2)*pitch])
    curves=paths.reshape(-1,2)
    low=curves.min(axis=0);high=curves.max(axis=0)
    paths+=edge-low
    wh=high-low+2*edge
    local_rad=(r*r+dr*dr)**1.5/np.maximum(abs(r*r+2*dr*dr-r*d2r),1e-12)
    result=dict(target_length_each_mm=length,track_count=tracks,centerline_pitch_um=pitch*1000,
        outer_spiral_min_radius_mm=float(local_rad.min()-offset_max),turn_min_radius_mm=core/2-offset_max,
        edge_mm=edge,straight_leads_each_end_mm=lead,one_spiral_arm_turns=theta/(2*np.pi),
        width_mm=float(wh[0]),height_mm=float(wh[1]),area_mm2=float(wh.prod()),
        physical_centerline_lengths_mm=[float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()) for q in paths],
        ports_mm=[[curve[0].tolist(),curve[-1].tolist()] for curve in paths])
    if verify:
        result.update(clearance(paths,pitch))
    return result,paths


def clearance(paths,pitch):
    """Audit sample-to-segment spacing against other lanes and distant same-lane turns."""
    answer=1e5
    for i,path in enumerate(paths):
        tree=cKDTree(path)
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        for j in range(i,len(paths)):
            query=paths[j]
            if j>i:
                ds,ix=tree.query(query,k=1)
                near=ds<1.2*pitch
                for d in (-1,0):
                    inds=np.clip(ix[near]+d,0,len(path)-2)
                    start=path[inds]; delta=path[inds+1]-start
                    q=query[near]-start
                    u=np.clip(np.sum(q*delta,axis=1)/np.sum(delta*delta,axis=1),0,1)
                    answer=min(answer,np.linalg.norm(q-u[:,None]*delta,axis=1).min(initial=1e5))
            else:
                # Exempt only the local arc around the same physical point.
                for a,b in tree.query_pairs(r=1.2*pitch):
                    if abs(arc[b]-arc[a])>.1:
                        answer=min(answer,np.linalg.norm(query[a]-query[b]))
    return dict(min_sampled_nonlocal_center_spacing_um=None if answer==1e5 else float(answer*1000),
                checked_spacing_um=pitch*1000,samples_per_path=len(paths[0]))


if __name__=='__main__':
    cases={}
    for key,length,n,r,turn in [('pump833',226.77,4,1,None),('pump919',203.93,4,1,None),
            ('pump833_local_half',226.77,4,1,.5),('pump919_local_half',203.93,4,1,.5),
            ('native833',333.3333333333333*.299792458/2.2-13,1,.25,None),
            ('native919',320*.299792458/2.2-13,1,.25,None)]:
        res,_=double_spiral(length,n,radius=r,turn_radius=turn,verify=True)
        cases[key]=res
    (HERE/'tiles.json').write_text(json.dumps(cases,indent=2)+'\n')
