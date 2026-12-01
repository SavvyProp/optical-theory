"""Convert the programmed output restoring pulse into on-chip pulse energy and peak power."""
import json
from run import HERE
from physical import Config, OPA, UnfilteredPump, SerialPump, Chain


def pulse(path):
    case = json.loads(path.read_text())['result']
    c, o = case['config'], OPA(**case['opa'])
    f = c['native_lines']
    cfg = Config(modes=c['banks'],teeth=f,parallel=1,bright=c['bright'],gain_db=c['gain_db'],
                 trim_db=c['trim_db'],cap_db=c['cap_db'],samples_per_tooth=c['fs']/f,min_samples=c['fs'],
                 spacing_ghz=c['pitch'],code='flat',noise=c['noise'],vacuum=c['source_vacuum'],
                 slot_ps=max(200.,2300./c['pitch']),terminal_pad=4.,terminal_roll=2.)
    chain = case.get('chain')
    if chain:
        engine = SerialPump(cfg,case['device_seed'],opa=o,chain=Chain(**chain))
        high = engine.high0
        groups = c['banks']//chain['group']
    else:
        engine = UnfilteredPump(cfg,case['device_seed'],opa=o)
        high = engine.r/engine.slope_opa**.5
        groups = c['banks']
    return dict(case=path.stem, simultaneous_pump_groups=groups, nominal_optical_peak_W_per_group=high**2/engine.T,
                pulse_optical_pJ_per_group=high**2*engine.winenergy, weighted_duration_ps=engine.T*engine.winenergy,
                restoring_guide_mm=o.length_mm, requested_gain_dB=c['gain_db'], chip_area_mm2=case['occupied_optical_mm2'])


if __name__ == '__main__':
    names = ['wider5-41','compact50','held39x2','serial39x2g2','serial41x2g4','precision42x3']
    rows = [pulse(p) for name in names if (p:=HERE/(name+'.json')).exists()]
    (HERE/'pump-peaks.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
