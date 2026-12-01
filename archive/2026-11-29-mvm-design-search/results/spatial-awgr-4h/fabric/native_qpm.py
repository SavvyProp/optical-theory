"""Emit input/target-idler spectral supports at each physical DFG guide.

The optional pair intensities are incoherent loading weights averaged along
stationary site visits. They are suitable for materials screening or plotting.
They do not replace coherent full-field propagation through a fabricated guide.
For a signed target, each listed pump mask is drawn from the unconstrained
phase-matched solution; changing QPM may require recompiling every mask.
"""
import json,math
from pathlib import Path
import numpy as np
from bank_holdouts import setup
from banked_star import NativeBanks,make_w
HERE=Path(__file__).resolve().parent
def calculate(name,g,hop=0):
    c,z=setup(name,'nominal');c.update(partial=g,signal_hop=hop+1,idler_hop=hop,walk_ps=0.,idler_walk_ps=0.,
        fit_steps=0,isolation_db=300.,band_order=0,port_db=0.,xt_db=15.,device_seed=430711)
    n=z['n'];w=make_w(np.random.default_rng(510077),n,'dense');op=NativeBanks(c,w,c['device_seed']);F,S,V,m,h=op.f,op.sites,op.passes,op.m,op.h
    f=np.arange(F);s=np.arange(S);indices=f[:,None]+f;freq=(f-(F-1)/2)*c['pitch']/1000.
    source=np.empty((V,S),int);sectors=np.empty((V,S),int);bank=np.empty((V,S),int)
    nominal=np.empty((V,S,F),bool);routed=np.empty((V,S,F),np.float32)
    hsrc=np.empty((h,m,F),complex)
    for bi in range(h):
        arm=op.mix[bi]@(np.exp(2j*np.pi*np.outer(np.arange(g),np.arange(g))/g)/g)
        for a in range(m):
            langs=np.arange(g)/g+(a//g)/m+op.uclock
            hsrc[bi,a]=arm[a%g]@np.exp(-2j*np.pi*langs[:,None]*f)/np.sqrt(m//g)
    coeff=np.fft.fft(op.pumps[:,:,op.sl],axis=-1)/op.FS
    p=np.abs(coeff[:,:,op.pump_u])**2
    bysite=np.zeros((S,F,F))
    for v in range(V):
        source[v]=(s-v*op.ss)%S;sectors[v]=source[v]//h;bank[v]=source[v]%h
        nominal[v]=f%g==sectors[v,:,None]%g;routed[v]=np.abs(hsrc[bank[v],sectors[v]])**2
        for site in s:
            bysite[site]+=routed[v,site,:,None]*p[v,site,indices]*op.ds**(2*v)*op.di**(2*(V-1-v))/m
    output_bank=(s[None,:]-op.istep*np.arange(V)[:,None])%S%h
    stem=name+'-g'+str(g)+'-i'+str(hop)
    np.savez_compressed(HERE/('material-support-'+stem+'.npz'),input_detuning_THz=freq,idler_detuning_THz=freq,
        input_teeth=f,output_teeth=f,pump_detuning_THz=(op.pump_u-(F-1))*c['pitch']/1000.,pump_sum=op.pump_u,signal_source_station=source,
        input_bank=bank,source_group=sectors,output_bank=output_bank,ideal_signal_support=nominal,measured_proxy_signal_weight=routed,
        pump_power_by_site_visit=p.astype(np.float32),pair_power_by_site=bysite.astype(np.float32))
    return dict(architecture=name,suffix=stem,n=n,native_buses=h,comb_teeth_per_bus=F,local_sorter_radix=g,sites=S,visits=V,
        native_pairs_per_ideal_site_visit=int(F*F//g),number_ideal_source_lines_at_one_site_visit=int(F//g),
        number_native_idler_lines_at_one_site_visit=F,all_source_idler_pairs_have_nonzero_route_weight_after_xt=True,
        union_local_signal_detuning_THz=[float(freq.min()),float(freq.max())],union_local_idler_detuning_THz=[float(freq.min()),float(freq.max())],
        local_sum_span_THz=(2*F-2)*c['pitch']/1000.,independent_MACs_per_physical_guide_visit=F,
        interpretation='Native desired idlers are contiguous on every physical guide; all F/g nominal input teeth participate, and finite fixed crosstalk populates the rest. The pair-power array sums incoherent contributions across visits. Scheduled phases enforce useful arbitrary weights and null many exterior idlers.')
if __name__=='__main__':
    rows=[]
    for name in ['one-64','two-64','one-128','two-128','one-256','four-32-wide-pitch']:
        for g in ([2,4] if 'four-32' in name else [2,8]):
            rows.append(calculate(name,g));(HERE/'native-material-support.json').write_text(json.dumps(rows,indent=1)+'\n')
