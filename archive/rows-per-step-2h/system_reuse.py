"""Repeat a selected optical audit input after independent reads of the same pump.

This checks the physical DFG reservoirs on a sampled set of actual programmed
buses, with identical post-front probe waveforms at reads 1, 32, 64 and 96.
It does not substitute a 96-vector full second layer.
"""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import numpy as np
from system_replay import HERE, archive, F, RAILS, D, N, carrier_map,masks,amplifier_candidate,write_json
from output_optics import OutputSettings,output_preemphasis
from folding import budget
from input_replay import CARDS, C, NG


def evaluate(record,buses=4):
    spec=record['spec']
    if spec.get('duplicate_word') or spec['input']['family']!='tree':
        raise ValueError("This audit selects a passive delayed binary tree and one-word input.")
    s=archive.System(**record['archive_settings'])
    R=D//spec['m'];mirror=spec.get('mirror',False)
    schedule=record['output_schedule'];ip=record['input_plan']
    op=OutputSettings(fold=R,slot_ps=s.slot_ps,**spec['output'])
    anchors,keep=carrier_map(R,op.anchor_offset,mirror,spec.get('mirror_band','lower'))
    p=amplifier_candidate(s)
    out=archive.output_amplifier(s,p,271914)
    front=archive.front_amplifier(s,p,42719)
    fs=out.fs
    logical,_=archive.draw_inputs(132847,96,'dense')
    waves=out.spectrum_to_wave(archive.native_spectra(logical))
    signals=np.concatenate([front.apply(u[None]+out.vacuum((1,RAILS,3*fs)))[0] for u in waves])
    probes=[0,31,63,95]
    signals[probes]=signals[0]
    trim=1/out.cell.out_filter[np.arange(F)*3]
    w=archive.weight(spec['seed'],0,None).reshape(RAILS,D,N)
    programmed=masks(R,op.anchor_offset,w,out.rail_trim[:,None]*trim[None,:],output_preemphasis(op),
                     2. if mirror else 1.,keep)
    route=budget(RAILS,s.slot_ps*R,s.gate_length,s.layout)
    window=archive.Window(per_word=fs,average_words=s.hold,release_start_words=s.release_start,
        calibration_iterations=s.calibration,persistent_refill=True,return_filter_halfwidth_teeth=s.return_filter_teeth,
        registration=s.registration,mux_taps=s.mux_taps)
    selected=anchors[np.rint(np.linspace(0,len(anchors)-1,buses)).astype(int)]
    om=2*np.pi*(np.fft.fftfreq(3*fs,archive.T/fs)-(F-1)/(2*archive.T))
    teeth=2*np.pi*(np.arange(F)-(F-1)/2)/archive.T
    trials=[]
    for r,o in ((0,0),(3,R//2),(7,R-1)):
        slot=schedule['slot_index'][r][o]
        beta=-13.*slot*s.slot_ps*C/NG
        wave=np.fft.ifft(np.fft.fft(signals,axis=-1)*np.exp(.5j*1e-6*beta*om**2),axis=-1)
        programmed_slice=programmed[r,o]*np.exp(.5j*1e-6*beta*teeth**2)
        source=selected
        if op.router=='natural':
            programmed_slice=np.roll(programmed_slice,o-op.anchor_offset,axis=1)
            source=source+o-op.anchor_offset
        conf=archive.Config(length_mm=s.length,depth=8,rows=1,gain_db=s.front+s.gain-s.mask_db,
            material=s.material,brightness=s.brightness,mid_loss_db=s.mid_loss,return_db=s.source_return,
            return_field=s.matrix_coupler,reads=s.read_count,samples=fs,nodes=s.nodes,groups=F,calls=len(wave),seed=spec['seed'],
            output_rail=r,input_excess_db=ip['slot_input_excess_db'][slot],
            output_excess_db=s.output_excess+s.normalization_db+route['per_output_rail'][r]['demux_db']+schedule['destination_loss_db'][r])
        z,emitted=archive.simulate_finite(conf,window,native_input_waves=wave,weights=w[r],
             encoded_weights=programmed_slice,group_ids=source,return_record=True,
             qpm_group=R if op.router=='natural' else 1)
        delta=np.linalg.norm(emitted[probes]-emitted[0],axis=1)/np.linalg.norm(emitted[0])
        trials.append(dict(destination=r,slot=slot,physical_carriers=source.tolist(),
            repeat_read_numbers=[j+1 for j in probes],relative_repeat_field_changes=delta.tolist(),
            max_relative_circulating_weight_drift_by_read=z['max_relative_circulating_weight_drift_by_read'],
            peak_pump_w=z['pump_peak_W'],mean_loaded_depletion=z['fractional_loaded_pump_loss_vs_free']))
    return dict(source=spec['name'],actual_reads=96,distinct_random_data_inputs=93,records=trials,
        max_relative_repeat_field_change=float(max(max(z['relative_repeat_field_changes']) for z in trials)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+')
    for name in p.parse_args().names:
        rec=next((HERE/'replay/results').glob(name))
        write_json(HERE/'replay/reuse'/rec.name,evaluate(json.loads(rec.read_text())))
