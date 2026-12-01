"""Joint radius, pitch, measured-proxy loss and 127-tooth coherent-return sensitivity."""
import cmath
import json
import math
from pathlib import Path

from sweep import floor, timing, optimum, return_drive, write_csv

HERE=Path(__file__).resolve().parent


def tile(b, t, pitch, radius):
    return floor(64,b,timing(64,b,t),cowound_pumps=True,pump_geometry="specified",
                 pump_routing=(1.47,pitch,radius))


def ceiling(fn,target,low,high):
    if fn(low)>target: return None
    for _ in range(60):
        mid=(low+high)/2
        if fn(mid)<=target: low=mid
        else: high=mid
    return low


def pulse_charge(n, loss, length_m, beta, jitter, reads, u, density):
    # Angular frequency is rad/ps; beta2 is ps2/m; the first-order term is residual
    # delay after frame registration. Known static distortion may be added externally
    # into the drive spectrum. Compute work supplied after optimizing only a common phase.
    indices=range(-(n-1),n)
    weights=[n-abs(i) if density=="anti_diagonal_ensemble" else 1 for i in indices]
    angles=[2*math.pi*.025*i for i in indices]
    trig=[cmath.exp(1j*(.5*beta*length_m*w*w+jitter*.001*w)) for w in angles]
    phase=sum(p*z for p,z in zip(weights,trig))/sum(weights)
    coherence=abs(phase)
    a=10**(-loss/20)
    warm=(1+(u*a)**2-2*u*a*coherence)/(1-u*u)
    cold=1/(1-u*u)
    actual=(cold+(reads-1)*warm)/reads
    ideal=return_drive(u,loss,reads)
    return dict(coherence=coherence,edge_to_center_quadratic_phase_rad=.5*beta*length_m*angles[-1]**2,
                drive_fraction=actual,excess_over_scalar_return=actual/ideal-1)


def main():
    table=[]; boundaries=[]; dispersion=[]
    for branches,periods in ((1,[6000.]),(2,[2388.375,2500.]),(3,[1536.,1600.]),
                            (4,[1088.,1152.,1200.,1250.,1500.,1600.,2000.])):
        for period in periods:
            base=tile(branches,period,.015,1.)
            m=base['pump_rail_mm_each']/1000
            for pitch in (.008,.012,.015,.017,.020,.025,.030):
                for radius in (.15,.25,.5,.75,1.,1.25,1.5,2.,3.,5.5,9.4):
                    data=tile(branches,period,pitch,radius)
                    for loss_per_m in (.5,2.57,3.87,6.1,7.2):
                        loss=.20+loss_per_m*m
                        table.append(dict(branches=branches,period_ps=period,pitch_um=pitch*1000,
                            inner_radius_mm=radius,photonic_mm2=data['area_mm2'],
                            crosstalk_and_loss_at_geometry_unverified=True,pump_rail_m=m,
                            propagation_db_m=loss_per_m,assumed_lumped_db=.2,return_db=loss,
                            drive_fraction_24_at_u072=return_drive(.72,loss,24),
                            drive_fraction_24_at_optimum=return_drive(optimum(loss,24),loss,24)))
            boundaries.append(dict(branches=branches,period_ps=period,
                max_radius_mm_at_pitch15um_for100=ceiling(lambda rad:tile(branches,period,.015,rad)['area_mm2'],100.,.001,10.),
                max_pitch_um_at_radius1mm_for100=1000*(ceiling(lambda pt:tile(branches,period,pt,1.)['area_mm2'],100.,.00001,.1) or 0.),
                area_1mm_pitch15um=base['area_mm2'],pump_mm=1000*m,return_db=.2+3.87*m))
            for beta in (0,.01,.025,.05,.075,.1,.2):
                for delta_t in (0.,10.,25.,50.,100.):
                    for u in (.72,.8):
                        for density in ('anti_diagonal_ensemble','flat'):
                            x=pulse_charge(64,.2+3.87*m,m,beta,delta_t,24,u,density)
                            dispersion.append(dict(branches=branches,period_ps=period,
                                beta2_ps2_per_m=beta,residual_delay_fs=delta_t,reads=24,u=u,spectrum=density,**x))
    write_csv('joint_routing.csv',table);write_csv('dispersion.csv',dispersion)
    (HERE/'sensitivity.json').write_text(json.dumps(boundaries,indent=2)+'\n')
    print(len(table),"joint routing parameter combinations;",len(dispersion),"spectral refill combinations.")

if __name__=='__main__': main()
