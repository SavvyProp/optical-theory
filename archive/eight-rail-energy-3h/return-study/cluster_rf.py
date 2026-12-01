"""RF drive and switch contrast of clustered two-vector load/release events."""
import json
from pathlib import Path

import numpy as np

from reconcile import reconcile
import replay
from rf_drive import Electrode


HERE=Path(__file__).resolve().parent


def simulate(q,widths,starts,loads):
    dt=.125
    samples=32768
    time=(np.arange(samples)-samples//2)*dt
    freq=np.fft.rfftfreq(samples,dt)
    ghz=freq*1000
    loss=(q.skin*(1+1j)*np.sqrt(ghz)+q.dielectric*ghz)*np.log(10)/200
    source=1/(1+1j*ghz/q.bw)
    h=[]
    z=(np.arange(32)+.5)*q.length/32
    for j in range(loads):
        dist=j*(q.length+q.pitch_extra)+z
        h.append(source*q.length/q.vpi_length*np.exp(-loss[:,None]*dist-
              2j*np.pi*freq[:,None]*(q.nrf-q.nopt)*(z-q.length/2)/.299792458).mean(axis=1))
    h=np.asarray(h)
    clear=np.ones_like(time,dtype=bool)
    active=np.zeros_like(time,dtype=bool)
    target=np.zeros_like(time)
    for start,width in zip(starts,widths):
        position=time-(start+width/2)
        target+=np.clip((width/2-abs(position))/q.desired_ramp+.5,0.,1.)
        active|=abs(position)<width/2-5
        clear&=abs(position)>width/2+5
    spec=np.fft.rfft(target)*np.mean(h.conj(),axis=0)/(np.mean(abs(h)**2,axis=0)+(q.ridge*q.length/q.vpi_length)**2)
    drive=np.clip(np.fft.irfft(spec,n=samples),-q.vlimit,q.vlimit)
    swings=np.fft.irfft(h*np.fft.rfft(drive),n=samples)
    power=np.sin(np.pi*swings/2)**2
    bad_on=np.max(1-power[:,active])
    bad_off=np.max(power[:,clear])
    return dict(wall_pj=float(np.sum(drive**2)*dt/50/q.efficiency),
                conservative_plateau_isolation_db=float(-10*np.log10(bad_on+bad_off)),
                max_voltage=float(max(abs(drive))),starts_ps=starts,widths_ps=widths)


def main():
    raw=json.loads((HERE.parent/"qualification/physical-gauss6.json").read_text())
    reference=reconcile(raw)
    rf=reference["rf_driver"]
    cfg=reference["settings"]
    q=Electrode(cfg["rf_mm"],group=cfg["rf_group"],vpi_length=23.,desired_ramp=4.5)
    signal=rf["signal_window_ps"]
    word=rf["partial_clear_window_ps"]
    release=rf["partial_release_window_ps"]
    shutter=word+max(3.6,rf["edge_ps"])
    groups=dict(signal=(128,[signal]*4),partial=(128,[release,release,word,word]),
                ingress=(8,[word]*2),shutter=(8,[shutter]*2))
    cases=[]
    for spacing in (500.,100.):
        traces={}
        total=0.
        for name,(count,widths) in groups.items():
            starts=[(j-len(widths)/2)*spacing for j in range(len(widths))]
            traces[name]=simulate(q,widths,starts,q.group)
            total+=traces[name]["wall_pj"]*count/q.group
        cases.append(dict(spacing_ps=spacing,parts=traces,cost_fj_mac=1000*total/(2*1024**2)))
    baseline=rf["driver_wall_pj_vector"]*1000/1024**2
    (HERE/"cluster-rf.json").write_text(json.dumps(dict(reference_isolated_fj_mac=baseline,
        cases=cases,difference_between_cluster_and_500ps_fj_mac=cases[1]["cost_fj_mac"]-cases[0]["cost_fj_mac"],
        scope="Absolute RF estimate uses a 4.096 ns nonperiodic-window approximation. All returns retain the independently phased RF deskew in the reference."),
        indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
