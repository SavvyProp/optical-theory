"""Link common-idler geometry and front conjugator to a loaded native return schedule."""
from dataclasses import replace,asdict
import json,math,sys,time,warnings
import numpy as np
from weak import HERE
from fixed import reference
sys.path.insert(0,str(HERE))
from quadrature import Front,cell,replay_quad
from duplex_material import run as search

def make(card,access_db=.10,delivery=.5,front_delivery=.25,front_relative=.75):
    k=card['native_teeth'];m=2;p=4;pitch=card['pitch_ghz'];speed=pitch/25;L=card['length_mm'];cent=card['slope_center_per_pj'];fcard=next(z for z in json.loads((HERE/'front-material-cards.json').read_text()) if z['k']==k)
    fL=fcard['length_mm']*math.sqrt(.032*front_relative*speed/(front_delivery*fcard['nominal_slope_per_pj']))
    if fL>fcard['length_mm']:raise ValueError('Requested front slope beyond guide card')
    c=reference(m,k,p,route='serpentine',common_bus='both',spacing_ghz=pitch,bright=60000,gain_db=23.2,trim_db=.18,
                model_fit='block',fit_samples=8,fit_group_teeth=12,fit_target_db=.26,fit_strength=.88,
                ppln_mm=L,walk_ps=card['pumpA_walk_ps'],idler_walk_ps=card['idler_walk_ps'],slices=9,steps=9,
                terminal_fit=0.,guard_fit=.9,samples_per_tooth=5,lap_db=.10+access_db,idler_lap_db=.10+access_db)
    strength=[math.sqrt(x*delivery/(c.slope*speed)) for x in cent];sec=card['center_normalized_section_fields']
    f=Front(duplex_guide=True,amplitude=.95,duplex_gain_A=strength[0],duplex_gain_B=strength[1],duplex_cross_db=43.,
            duplex_signalB_walk_ps=card['signalB_walk_ps'],duplex_pumpB_walk_ps=card['pumpB_walk_ps'],duplex_sections_A=sec[0],duplex_sections_B=sec[1],
            duplex_extra_relative=min(.5,card['peak_parasitic_over_weakest_wanted_field']),duplex_extra_mismatch_rad=2.,
            duplex_native_db_cm=.76,duplex_high_db_cm=.69,duplex_material_note='scalar EIM, dual binary QPM and one explicitly simulated auxiliary parasitic idler',
            front_ppln_mm=fL,front_relative_slope=front_relative,front_native_db_cm=.76,front_high_db_cm=.69,
            front_walk_ps=fcard['front_walk_ps']*fL/fcard['length_mm'],front_idler_walk_ps=fcard['front_idler_walk_ps']*fL/fcard['length_mm'],
            front_nslices=5,front_fit='weak matrix',front_shared_pump=True)
    for slot in (135.,140.,148.,160.,175.,190.,208.):
        d=(slot-140)*.299792458/2.2/10*.08;x=replace(c,slot_ps=slot,lap_db=c.lap_db+d,idler_lap_db=c.idler_lap_db+d)
        try:place=cell(x,f)
        except ValueError:continue
        if place['return_geometry_ok']:return x,f,fcard
    raise ValueError('No fitted physical return')

def run(geometries=60,k=64,access_db=.10,delivery=.5,calls=6):
    if geometries:search(count=geometries)
    status=json.loads((HERE/'duplex-material-status.json').read_text());choices=[z for z in status['verified'] if z['native_teeth']==k and 'center_normalized_section_fields' in z]
    if not choices:return dict(artifact='duplex-material-status.json',failed='No verified joint-source card at requested aperture')
    card=max(choices,key=lambda z:z['score']);path=HERE/'material-duplex-loaded.jsonl';start=time.time();c,f,fc=make(card,access_db,delivery)
    try:
        with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);r=replay_quad(c,f,908173,calls,1)
    except (ValueError,ArithmeticError) as exc:r=dict(config=asdict(c),front=asdict(f),failed=str(exc))
    r.update(source_card=card,front_card=fc,delivered_fraction_of_ideal_eta=delivery,front_delivery_fraction_of_ideal_eta=.25,mode_access_db_per_visit=access_db,seconds=time.time()-start,kind='dense',name=f'EIM-N{4*k}-access{access_db:g}-delivery{delivery:g}-{status["geometries"]}')
    with path.open('a') as out:out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    return dict(artifact=path.name,optical_loaded=bool(r.get('stages')),case=r['name'],reason=r.get('failed',''))
