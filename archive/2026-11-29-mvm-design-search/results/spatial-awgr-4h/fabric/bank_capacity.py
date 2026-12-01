"""Probe native width through the complete pump-grid and optical site boundaries.

The weak-program power is specific to the unitary Fourier/Hankel construction,
using zero dispersion and ideal coherent return without depletion. It is a
pre-screen before a true nonlinear noisy replay. Area-only capacity can be
much larger than the width for which the returned optical pulse is viable.
"""
import json,math
from pathlib import Path
from bank_geometry import audit
HERE=Path(__file__).resolve().parent


def weak_rail(n,visits,pitch,lap_db=.15,gain=30.,slope=.032,port_db=1.4,ret_db=1.08):
    logdrive=(visits-1)*lap_db+port_db-gain
    if logdrive>2400:return dict(fresh=1e250,reused=1e250,log_drive_db=logdrive)
    # Unit-norm matrix rows require N squared Frobenius power. A 50:50
    # temporal splitter supplies the one-period working signal. Loss at each
    # signal or idler visit appears once in the reference path amplitude.
    pump=1000*2*10**(logdrive/10)/(n*.25*slope*pitch/25.)
    out=1000*.0000001282*180000*(1-10**(-gain/10))/(.121*n)
    hotfac=1-10**(-ret_db/10.)
    return dict(fresh=pump+out,reused=pump*hotfac+out,log_drive_db=logdrive)


def run():
    best={};feasible=0;count=0
    for m in range(1,9):
        for d in range(1,259//(m*m)+1):
            F=m*m*d
            if 2*F-1>516:continue
            for h in range(1,25):
                # Even the waveguide, converter, local gates, and per-bus gain
                # exceed 100 mm² once this independently counted bound fails.
                if h*m*(1.25+4*.35+2*.475)+h*(.75+.75+.35)>100:break
                for pitch in (12.5,25.,50.,100.,200.):
                    if (2*F-2)*pitch>6500:continue
                    for g in [q for q in (1,2,m) if q>0 and m%q==0]:
                        for tech in ('experimental-proxy','drawn-arm-floor'):
                            for clock in (120.,160.,200.):
                                # Filtered here to uniform issue because the
                                # scalar SOA recovery and one regular fiber
                                # mask train assume a fixed inter-vector gap.
                                opts=[audit(h,m,d,g,pitch,clock,1.9,k,tech) for k in (1,2,3,4,5,6)]
                                opts=[q for q in opts if q and q['schedule_ok'] and q['uniform_starts']]
                                if not opts:continue
                                q=max(opts,key=lambda z:z['useful_TOPS']);count+=1
                                if q['area_mm2']>100:continue
                                feasible+=1;oo={k:v for k,v in q.items() if k not in ('sites','input_macro')};w=weak_rail(q['n'],q['active_visits_per_guide'],pitch);oo['weak_pulse_screen_fj']=w
                                for B in (50,100):
                                    if q['area_mm2']>B:continue
                                    for cls,flag in [('all',True),('spatial',h>1),('one_bus',h==1)]:
                                        if not flag:continue
                                        for thresh,cost in [('site-only',0),('weak-96-floor-under-10',w['reused']),('weak-fresh-under-10',w['fresh'])]:
                                            if cost>=10:continue
                                            key=f'{B} {tech} {cls} {thresh}';score=(q['n'],q['intrinsic_TOPS_per_mm2'])
                                            if key not in best or score>best[key][0]:best[key]=score,oo
    result=dict(tested=count,area_legal=feasible,h_range=[1,24],m_range=[1,8],x='d up to complete 516-tooth source bound',
                assumptions='optimistic compact 1.9 mm gates, 0.15 dB/visit, 1.4 dB ports, 30 dB restoration, 0.032/pJ at 25 GHz, 180k photons, 25% pump wall efficiency, 12.1% SOA incremental efficiency, ideal 1.08 dB resident return and infinite reads, zero QPM loss and depletion',
                entries={k:v[1] for k,v in best.items()})
    (HERE/'complete-capacity-screen.json').write_text(json.dumps(result,indent=1)+'\n')
    print(count,feasible)
if __name__=='__main__':run()
