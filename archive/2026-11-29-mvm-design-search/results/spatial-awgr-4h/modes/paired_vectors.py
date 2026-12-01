"""One arbitrary real W handles two independent input columns via conjugate restoration."""
from dataclasses import replace,asdict
from functools import partial
import json,math,sys,time,warnings
import numpy as np
from weak import HERE,layout,site_prices
from ring import Config,native_weights
sys.path.insert(0,str(HERE))
from audit import floorplan,optical_calendar
from electrical import gate_schedule
from quadrature import QuadStage,Front,decompose,cell,replay_quad

def shared_matrix(rng,n,kind):
    w=native_weights(rng,n//2,kind)
    return np.kron(np.eye(2),w)

class TwoColumns(QuadStage):
    def __init__(self,c,f,seed,*,after):
        self.after=after
        super().__init__(c,f,seed)
        self.B.mask_scale=0.
    def program(self,w):
        a,b=decompose(w.real)
        if np.linalg.norm(b)>1e-7*max(1.,np.linalg.norm(a)):raise ValueError('TwoColumn has only one independent matrix')
        if self.Di is not None:
            mask=(self.invDi.conj()@a).conj() if self.after else a@self.invDi
        else:mask=(a/self.d[:,None])[self.rev,:].conj() if self.after else a[:,self.rev]/self.d.conj()[None,:]
        self.A.program(mask)
    def flow(self,field,rng,ret=None,training=False):
        oldfront,oldbank,_=ret if ret is not None else (None,None,None)
        if self.after:
            pre,newbank,stat=self.A.flow(field,rng,oldbank,training)
            _,out,newfront,energy,dep=self.converter(pre,rng,oldfront,training,quantum_input=True)
            if self.c.vacuum and not training:
                sigma=math.sqrt((1-self.front_a**2)*self.r.fs/(4*self.c.bright))
                out+=sigma*(rng.normal(size=out.shape)+1j*rng.normal(size=out.shape))
        else:
            _,conj,newfront,energy,dep=self.converter(field,rng,oldfront,training)
            out,newbank,stat=self.A.flow(conj,rng,oldbank,training)
        return out,(newfront,newbank,None),dict(front=energy,front_depletion=dep,banks=stat['pump_pj'],bank_depletion=stat['depletion'])

def geometry(c,f):
    d=asdict(c);m=c.modes;cl=optical_calendar(d);base=layout(d);plan=floorplan(d);gates=gate_schedule(d)
    ref=cell(c,replace(f,temporal_weave=False,duplex_guide=False));site=site_prices()
    # Independent finite capture gate at the front or the egress conjugator.
    extra_gate=m*site['eo_gate_including_guard_and_register_selectors']*c.gate_mm/4
    extras=ref['extra_optical_front_mm2']+extra_gate
    # At unity electronic gain all filtering is passive and the two SOA
    # chips need no sites. The native optical filter remains in the circuit.
    if c.gain_db<=0:extras-=m*site['gain_die']
    floor=base['counted_area_mm2']+extras;area=plan['nominal_occupied_optical_mm2']+extras
    ng=gates['device_pulses']+m
    gp=(gates['equivalent_device_ps_linear_ramps']+m*(1000/c.spacing_ghz+2*c.read_margin_ps+2*c.read_gate_ps/3))/50
    rate=base['rate_gvec_s'];n=c.modes*c.teeth
    return dict(physical_dfg_guides=m*c.parallel+m,front_or_back_fixed_tone_guides=m,programmed_banks=1,
                physical_gate_pulses_per_vector=ng,voltage_edges_per_vector_pair=2*ng,gate_pj_1V=gp,gain_dies=m if c.gain_db>0 else 0,
                area_site_floor_mm2=floor,nominal_occupied_optical_mm2=area,
                return_geometry_ok=bool(plan['positive_flight'] and cl['pass_signal_packet'] and cl['pass_idler_packet']),
                TOPS=4*n*n*rate/1000,rate_Gvec_s=rate,rate_real_columns_Gvec_s=2*rate)

def run(k=64,bright=60000,gain=22.,g=.95,after=False,front_slope=1.,calls=7,seed=914303,trim=.18,
        front_lap_db=1.08,front_reads=96,geometry_front=False,front_delivery=.35,fit_rounds=1,fit_target=.22,loaded_front_fit=False):
    card=next(z for z in json.loads((HERE/'frozen-candidates.json').read_text())['candidates'] if z['id']=='locked-iq256')
    c=replace(Config(**card['config']),teeth=k,bright=bright,gain_db=gain,trim_db=trim if gain>0 else 0.,fit_samples=8,
              model_fit='scalar',fit_target_db=fit_target,fit_rounds=fit_rounds,samples_per_tooth=5,steps=3,slices=2)
    add=.05 if card['front']['front_shared_pump'] else 0.
    a=10**(-(front_lap_db+add)/20);w=1-1/front_reads
    u=2*w*a/(1+w*a*a+math.sqrt((1+w*a*a)**2-4*(w*a)**2)) if w else 0.
    f=replace(Front(**card['front']),amplitude=g,front_fit='weak matrix' if after else 'loaded scalar',front_relative_slope=front_slope,front_signal_tap=1.,
              front_nslices=max(3,math.ceil(g/.45)),front_pump_lap_db=front_lap_db,front_reads=front_reads,front_coupling=u)
    if loaded_front_fit:
        scale=10**((f.lower_port_db-gain)/20)/math.sinh(g) if after else 1.
        f=replace(f,front_fit='loaded matrix',front_fit_samples=2*k,front_probe_scale=scale)
    front_card=None
    if geometry_front:
        front_card=next(x for x in json.loads((HERE/'front-material-cards.json').read_text()) if x['k']==k)
        L=front_card['length_mm']*math.sqrt(c.slope*front_slope/(front_delivery*front_card['nominal_slope_per_pj']))
        if L>front_card['length_mm']:raise ValueError('Requested front strength exceeds the projected delivered ridge')
        f=replace(f,front_ppln_mm=L,front_walk_ps=front_card['front_walk_ps']*L/front_card['length_mm'],
                  front_idler_walk_ps=front_card['front_idler_walk_ps']*L/front_card['length_mm'],front_high_db_cm=.69,front_native_db_cm=.76)
    t=time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            r=replay_quad(c,f,seed,calls,1,stage_engine=partial(TwoColumns,after=after),weights=shared_matrix,geometry=geometry)
        n=c.modes*k;M=2*n*n;z=r['area_and_parts']
        for stage in r['stages']:stage['fj_mac']=stage['pj_vector']*1000/M
        en=max(s['pj_vector'] for s in r['stages']);r.update(useful_real_macs_per_issue=M,real_n=n,independent_input_vectors_per_issue=2,
                    core_with_1V_gate_fj=(en+z['gate_pj_1V'])*1000/M,all_rail_DC_headroom_mW_10fJ=(.01*M-en-z['gate_pj_1V'])*z['rate_Gvec_s'],
                    notes='One real arbitrary W, two independent columns. Matrix width is M rails times K teeth. Both input and output encode the same order x+i y.')
    except (ValueError,ArithmeticError) as exc:r=dict(config=asdict(c),front=asdict(f),failed=str(exc))
    r.update(post_conjugator=after,physical_resident_pumps=multipumps(c),source_front_card=front_card,
             source_condition='phenomenological bank, scalar EIM reflection pairs on conjugator' if geometry_front else 'phenomenological projected couplings',seconds=time.time()-t,
             name=f'dual-column-N{2*k}-{after}-B{bright:g}-G{gain:g}-g{g:g}-eta{front_slope:g}-lap{front_lap_db:g}-R{front_reads}-s{seed}')
    with (HERE/'paired-vector-loaded.jsonl').open('a') as f:f.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    return dict(artifact='paired-vector-loaded.jsonl',case=r['name'],optical_loaded=bool(r.get('stages')),reason=r.get('failed',''))
def multipumps(c):return dict(programmable_comb_channels=c.modes*c.parallel,fixed_front_or_terminal_tones=c.modes,high_teeth_per_programmable_comb=2*c.teeth-1)

def basis():
    from fixed import reference
    rows=[]
    for after in (False,True):
        for m,k,p in ((2,4,2),(2,8,4),(4,8,2)):
            c=reference(m,k,p,bright=1e-10,reads=1,edge_ps=0.,noise=False,vacuum=False,isolation_db=305.,facet_jitter=0.,
                        walk_ps=0.,slices=1,steps=16,guard_fit=0.,terminal_fit=0.,gain_db=120.,cap_db=120.,common_bus='both',tree_jitter=0.)
            f=Front(amplitude=.7,front_nslices=4,front_walk_ps=0.,front_reads=1,front_carrier_jitter=0.,arm_phase_rms=0.)
            n=2*m*k;rng=np.random.default_rng(38027);st=[TwoColumns(c,f,471+j,after=after) for j in range(2)]
            truth=np.eye(n);y=st[0].encode(truth);err=[]
            for stage in st:
                w=shared_matrix(rng,n,'dense');stage.program(w);truth=truth@w.T
                y,_,_=stage.flow(y,rng,training=True);y*=np.sqrt(stage.r.gain);v=stage.encode(truth)
                err.append(np.linalg.norm(y-v)/np.linalg.norm(v))
            rows.append(dict(external_rails=m,teeth=k,parallel=p,native_matrix_n=n//2,independent_columns=2,
                             post_conjugator=after,first_full_basis_error=err[0],second_full_basis_error=err[1]))
    (HERE/'paired-vector-basis.json').write_text(json.dumps(rows,indent=1)+'\n')
    return rows

if __name__=='__main__':print(basis())
