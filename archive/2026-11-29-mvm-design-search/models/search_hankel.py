"""Search full-output Hankel schemes for the 128 by 128 signed-comb benchmark.

The universal option executes exact real Fourier-masked sums on square tiles.
It retains every logical idler of each tile. A configurable number of visits
coherently accumulate on an internal idler, followed by partial-field combining
and regeneration of the original optical comb.
The serial controls reproduce the archived DFG/FWM product assumptions. A
generic-factor depth and one synthesized factor program do not certify a
compiler for every supplied matrix.

propose, evaluate and validate are the controller interface. See --help for
standalone replay. No measurement of any complete device is assumed.
"""
import argparse
import json
from functools import lru_cache
from math import ceil, exp, log2, sqrt

import numpy as np
import search_circulant
import search_charge
from scipy.linalg import solve
from scipy.optimize import minimize_scalar

from hankel_fourier_sum import compile_slots
from multirow_energy import observe
from optimization_workload import challenge_cases, dense_case
from pump_reuse import empty_idler_mix
from sfg_system import COUPLING, Design, N, OUTPUT_PHOTON_FJ, PUMP_FJ, Q, SIGNAL_PHOTON_FJ, mix
from two_beam_mvm import PUMP_PHOTON_FJ
from hankel_displacement_energy import ETA, NF, PHOTON_PJ, SOA
from hankel_product_viability import initial_factors

FJ_PER_PJ = 1000.
PUMP_SLOPE = FJ_PER_PJ * Q / PUMP_FJ   # inverse pJ in the 20 ps operating envelope
DEPTH = 66
DESIGN = Design()
MACS = N*N
MASK_VISITS_PER_COLUMN_STRIP = N // 2
RATES = (.25, .5, 1.)
SLOPES = (1., 2., 4., 8.)


def db_power(loss_db):
    return 10.**(-loss_db/10.)


def _native(value):
    return value.item() if isinstance(value, np.generic) else value


def propose(rng, parent=None):
    """Mutate one physical design, or start a new full or product family."""
    if parent is None or rng.random() < .19:
        family = rng.choice(("masked", "dfg", "fwm"), p=(.76, .12, .12))
        if family == "masked":
            return dict(kind="masked", width=int(rng.choice((16, 32, 64, 128))),
                        reuse=int(rng.choice((4, 8, 16, 32, 64))),
                        stages=int(rng.choice((1, 2, 4, 8))), carry=int(rng.choice((1,2,4,8,16,32))),
                        signs=str(rng.choice(('random','golay'))),
                        output_signs=str(rng.choice(('none','random','golay'))),
                        block_calibration=bool(rng.integers(2)),
                        receiver_share=int(rng.choice((1,2,4,8))),
                        input_headroom=float(rng.choice((sqrt(3),3.))),
                        compiler=str(rng.choice(('fourier','weighted'))),
                        lock=str(rng.choice(('passive','pilot'))),
                        rate=float(rng.choice(RATES)),
                        slope=float(rng.choice(SLOPES)), read_rms=float(rng.choice((.065, .075, .085))),
                        pump_scale=float(rng.choice((.65, .85, 1., 1.25))))
        return dict(kind=str(family), rate=float(rng.choice(RATES)), sections=int(rng.choice((2, 6, 11, 22))),
                    pump_mw=float(rng.choice((25., 40., 65., 90.))),
                    ref_mw=float(rng.choice((33., 50., 75., 100.))),
                    packet_pj=float(rng.choice((.5, 1., 2., 3.))))
    c = dict(parent)
    knobs = (dict(width=(16, 32, 64, 128), reuse=(1, 2, 4, 8, 16, 32, 64),
                  stages=(1, 2, 4, 8, 16, 32), carry=(1,2,4,8,16,32,64), rate=RATES, slope=SLOPES,
                  signs=('random','golay'), compiler=('fourier','weighted'), lock=('passive','pilot'),
                  output_signs=('none','random','golay'), input_headroom=(sqrt(3),2.,3.),
                  block_calibration=(False,True),
                  receiver_share=(1,2,4,8),
                  read_rms=(.06, .065, .07, .075, .08, .085, .09),
                  pump_scale=(.55, .65, .75, .85, 1., 1.15, 1.35))
             if c['kind'] == "masked" else
             dict(rate=RATES, sections=(1, 2, 3, 6, 11, 22, 33, 66),
                  pump_mw=(20., 25., 33.33, 40., 50., 65., 80., 100.),
                  ref_mw=(25., 33.33, 50., 66.67, 75., 100.),
                  packet_pj=(.25, .5, .75, 1., 1.25, 1.5, 2., 2.5, 3.)))
    name = str(rng.choice(tuple(knobs)))
    c[name] = _native(rng.choice(knobs[name]))
    return c


def _share_receivers(ready,frame,requested,minimum_pitch):
    """Pack complete optical row blocks onto reusable n-channel receiver banks."""
    share = 1
    while 2*share<=min(len(ready),requested) and frame/(2*share)>=minimum_pitch:
        share *= 2
    if share==1:
        return share,np.zeros_like(ready)
    waits = np.zeros_like(ready)
    for left in range(0,len(ready),share):
        group = np.mod(ready[left:left+share],frame)
        order = np.argsort(group)
        slots = np.arange(share)*frame/share
        best_max = float('inf')
        for start in group:
            for rotation in range(share):
                target = np.roll(slots,rotation)+start
                delays = np.mod(target-group[order],frame)
                if delays.max()<best_max:
                    waits[left+order]=delays
                    best_max = delays.max()
    return share,waits


def mask_schedule(c):
    """Enumerate slots modulo the frame, including finite guide flight time."""
    n, g = c['width'], c['reuse']
    size = c.get('size',N)
    lanes = c.get('mask_lanes',1)
    if n < 2 or size % n or n % (2*lanes):
        raise ValueError("Tile and mask lanes must partition the matrix.")
    slots_per_tile = n//(2*lanes)
    visits_per_strip = (size//n)*slots_per_tile
    period = c.get('period_ps',20.)
    if g <= 0 or visits_per_strip % g:
        raise ValueError("Reuse must divide the number of visits per column strip.")
    if c['stages'] < 1 or c['rate'] not in RATES:
        raise ValueError("Bad station count or vector rate.")
    # Payload service rate excludes one dark calibration vector slot per 100 ns.
    pilot_rate = .01 if c.get('lock')=='pilot' and min(c.get('carry',1),slots_per_tile,g)>1 else 0.
    read_overhead = 192/1e6 if c.get('block_calibration') else 0.
    frame_ps = 1000/(c['rate']*(1+read_overhead)+pilot_rate)
    copies = visits_per_strip // g
    stages = min(c['stages'], g)
    if g % stages:
        raise ValueError("Straight sections must divide the visits per data copy.")
    laps = g // stages
    occupied_ps = period*(1+(slots_per_tile-1)/n)
    minimum_pitch = occupied_ps + 160.
    # Price the same fully settled 160 ps switch interval as the row readers.
    while frame_ps / laps < minimum_pitch:
        stages *= 2
        laps //= 2
    pack = 1
    while 2*pack <= copies and frame_ps / (2*pack*laps) >= minimum_pitch:
        pack *= 2
    pitch = frame_ps / (pack*laps)
    # Slot offsets are integer multiples of pitch. A lap advances by one
    # slot modulo the frame for all returning packets; the fresh copies occupy
    # slots 0,laps,2*laps,... . Internal stage latencies change only the phase.
    wraps = max(0, ceil((260*stages + 60 - pitch) / frame_ps))
    flight_ps = wraps * frame_ps + pitch
    offsets = {(copy*laps + lap) % (pack*laps)
               for copy in range(pack) for lap in range(laps)}
    assert len(offsets) == pack*laps and pitch >= minimum_pitch
    strips = size // n
    banks_per_strip = copies // pack
    lengths = np.arange(g)
    delay_loss = c.get('delay_loss_db_ns',.10)
    residual_transit_ns = (flight_ps-stages*260)/1000
    losses = lengths*c.get('section_loss_db',.2) + (lengths//stages)*(.2+delay_loss*residual_transit_ns)
    visits = visits_per_strip*strips
    h = min(c.get('carry',1), slots_per_tile, g)
    if h < 1 or (slots_per_tile) % h:
        raise ValueError("Subgroup length must divide the Fourier tile slots.")
    groups = visits_per_strip//h
    # Each exiting partial has one known physical station, time and row tile.
    # A binary time demux on an occupied port sends each partial to its own
    # fixed delay. Input copies packed in one ring need separate launch delays.
    fanout, partial_times = {}, []
    for k in range(h-1,visits_per_strip,h):
        copy, visit = divmod(k,g)
        lap, stage = divmod(visit,stages)
        port = (copy//pack,stage)
        fanout[port] = fanout.get(port,0)+1
        arrival = (copy%pack)*laps*pitch+lap*flight_ps+(stage+1)*260
        arrival += (slots_per_tile-1-(k%(slots_per_tile)))*period/n
        partial_times.append(arrival)
    times = np.array(partial_times).reshape(strips,-1)
    deskew_ns = float(np.max(np.ptp(times,axis=1))/1000)
    # Receivers for different row blocks can finish at different times: the
    # signed holds retain them until the one native output comb is written.
    launch_ns = (pack-1)*laps*pitch/1000
    router_db = .2*ceil(log2(max(fanout.values())))
    ready = np.max(times,axis=1)
    requested = 1 if c.get('charge') else c.get('receiver_share',1)
    share,receiver_waits = _share_receivers(ready,frame_ps,requested,minimum_pitch)
    read_wait_ns = float(receiver_waits.max()/1000)
    ready = ready+receiver_waits
    router_db += .2*log2(share)
    deskew_ns += read_wait_ns
    hold_depth = np.floor((ready.max()-ready)/frame_ps).astype(int)+1
    holds = int(n*np.sum(hold_depth))
    subend = (lengths//h+1)*h-1
    idler_hop_db = .10-10*np.log10(.99) if pilot_rate else .10
    idler_suffix = db_power(losses[subend]-losses + (subend-lengths)*idler_hop_db)
    guides = strips*banks_per_strip*stages
    # An L-way normalized coherent output sum is unavoidable in this layout.
    # Each tree handles n wavelengths simultaneously. Its paths require
    # per-slot broadband delay and pump/idler phase registration.
    parts = dict(nonlinear_guides=guides, pump_injection_ports=guides, idler_band_filters=guides,
                 data_switches=strips*banks_per_strip if laps > 1 else 0,
                 pump_comb_sources=strips, input_comb_sources=1, output_comb_sources=1, lo_sources=1,
                 simultaneous_pump_programmers=guides, active_pump_controls=2*(2*n-1)*guides,
                 input_data_modulators=size, input_splitters=strips*(copies-1), wdm_input_demux=int(strips>1),
                 output_accumulator_couplers=strips*(groups-1),
                 registered_partial_paths=visits//h,
                 fixed_partial_deskew_delays=visits//h,
                 time_demux_binary_switches=strips*sum(count-1 for count in fanout.values()),
                 common_output_quadrature_settings=size,
                 incremental_idler_delays=guides if h>1 else 0,
                 idler_recirculation_switches=guides if h>1 else 0,
                 partial_route_outputs=visits//h, matched_receiver_demux_banks=strips//share,
                 read_bank_binary_switches=(share-1)*strips//share,
                 read_bank_deskew_delays=int(np.sum(receiver_waits>1e-7)),
                 read_bank_hold_selectors=size if share>1 else 0,
                 balanced_receivers=size//share, held_samples=holds, extra_hold_selectors=holds-size,
                 native_output_modulators=size, wdm_output_mux=1)
    if h>1 and c.get('lock')=='pilot':
        parts.update(balanced_phase_monitors=2*guides, pilot_tone_sources=2,
                     idler_phase_servos=guides, idler_delay_servos=guides)
    if c.get("cyclic"):
        parts.update(active_pump_controls=2*n*guides, paired_band_readouts=size//share,
                     paired_lo_phase_settings=size//share, paired_wdm_ports=2*size//share)
    if c.get("charge"):
        search_charge.receiver_parts(parts,n,strips,fanout,groups,ready.max(),frame_ps,size)
    return dict(width=n, strips=strips, copies=copies, stages=stages, laps=laps, guides=guides,
                packed_copies=pack, banks_per_strip=banks_per_strip,
                pitch_ps=pitch, flight_ps=flight_ps, visits=visits, parts=parts,
                path_transmission=db_power(losses), idler_suffix=idler_suffix,idler_hop_db=idler_hop_db,
                groups=groups, carry=h, guard_ratio=1+(slots_per_tile-1)/n,
                receiver_share=share,receiver_max_wait_ns=read_wait_ns,
                max_deskew_ns=deskew_ns, max_launch_wait_ns=launch_ns, router_db=router_db,
                input_wait_db=delay_loss*launch_ns, deskew_db=delay_loss*deskew_ns,
                max_residence_ns=laps*flight_ps/1000,
                frame_ps=frame_ps)


@lru_cache(maxsize=12)
def _weighted_solver(n, loss):
    """Minimum pump cost left inverse on each independent anti-diagonal."""
    frequencies = 2*np.pi*(np.arange(n//2)+.5)/n
    angles = np.outer(np.arange(n), frequencies)
    basis = np.concatenate((np.cos(angles),-np.sin(angles)),axis=1)
    efficiencies = np.tile(loss,2)
    projectors = []
    for diagonal in range(2*n-1):
        columns = np.arange(max(0,diagonal-n+1),min(n,diagonal+1))
        rows = basis[columns]
        weighted = rows*efficiencies
        # Each positive diagonal weight preserves full real rank on the
        # physical support. Omitted diagonals remain degrees of freedom.
        projector = solve(weighted@rows.T,weighted,assume_a='pos').T
        projectors.append((columns,projector[:n//2]+1j*projector[n//2:]))
    return projectors


@lru_cache(maxsize=2)
def _input_signs(method):
    if method=='random':
        return np.random.default_rng(179891).choice([-1.,1.],N)
    if method=='golay':
        a,b = np.ones(1),np.ones(1)
        while len(a)<N:
            a,b = np.r_[a,b],np.r_[a,-b]
        return a
    raise ValueError("Input sign program must be random or golay.")


@lru_cache(maxsize=24)
def _program(wbytes, n, sign_method='random', loss=()):
    """Use the archived half-Fourier compiler on disjoint blocks.

    The local column labels descend in physical frequency on each native strip.
    Reversing program columns offline implements that label convention. A
    linear phase shift on the pump and compensating inverse idler shift apply
    the input mask while the data stays on a straight or returning guide.
    """
    w = np.frombuffer(wbytes, dtype=np.float64).reshape(N,N)
    strips, slots = N//n, n//2
    pumps = np.empty((strips, MASK_VISITS_PER_COLUMN_STRIP, 2*n-1), complex)
    rotations = np.exp(-2j*np.pi*np.outer(np.arange(slots)+.5, np.arange(n))/n)
    pump_phases = np.exp(2j*np.pi*np.outer(np.arange(slots)+.5, np.arange(2*n-1))/n)
    signs = _input_signs(sign_method)
    w = w*signs[None, :]
    for strip in range(strips):
        for block in range(strips):
            tile = w[block*n:(block+1)*n, strip*n:(strip+1)*n][:, ::-1]
            if loss:
                local = tuple(loss[block*slots:(block+1)*slots])
                fields = np.empty((slots,2*n-1),complex)
                for diagonal,(columns,projector) in enumerate(_weighted_solver(n,local)):
                    fields[:,diagonal] = projector@tile[diagonal-columns,columns]
                row,column = np.indices(tile.shape)
                check = (fields.T@rotations.conj()).real[row+column,column]
                np.testing.assert_allclose(check,tile,rtol=1e-10,atol=1e-12)
            else:
                _, fields = compile_slots(tile)
            pumps[strip, block*slots:(block+1)*slots] = fields*pump_phases
    if not loss:
        assert np.isclose((abs(pumps)**2).sum(), 2*np.linalg.norm(w)**2/n)
    return pumps, rotations, signs


@lru_cache(maxsize=24)
def _triplet_transfer(n,cyclic,pump_fs,idler_fs):
    """Centered weak field kernel for linear group-delay mismatch in one guide."""
    row,col = np.indices((n,n))
    if cyclic:
        address = (row-col)%n
        raw = address+col
        pump_offset = address-(n-1)/2
        idler_offset = raw-(n-1)
    else:
        pump_offset = row-col
        idler_offset = row-(n-1)/2
    return np.sinc(50e9*1e-15*(idler_fs*idler_offset-pump_fs*pump_offset))


def _continuous_program(w, n, c=None, s=None):
    if c and c.get('walkoff_equalization'):
        kernel = _triplet_transfer(n,c.get('cyclic',False),c.get('pump_walkoff_fs',0.),
                                   c.get('idler_walkoff_fs',0.))
        if np.min(abs(kernel))<1e-12:
            raise ValueError("A required weak optical triplet has zero transfer.")
        w = w/np.tile(kernel,(N//n,N//n))
    if c and c.get('output_signs','none')!='none':
        w = w*_row_signs(c['output_signs'])[:,None]
    if c and c.get("cyclic"):
        return search_circulant.program(np.ascontiguousarray(w,dtype=np.float64).tobytes(),n,c.get("signs","random"))
    loss = ()
    if c and c.get('compiler')=='weighted':
        if s is None:
            s=mask_schedule(c)
        local = s['path_transmission']*s['idler_suffix']
        loss = tuple(np.tile(local,MASK_VISITS_PER_COLUMN_STRIP//len(local)))
    signs = c.get('signs','random') if c else 'random'
    return _program(np.ascontiguousarray(w, dtype=np.float64).tobytes(), n,signs,loss)


def _program_for(w,n,c=None,s=None):
    pumps,rotations,signs = _continuous_program(w,n,c,s)
    if c and c.get("weight_bits"):
        from weight_precision import staged
        if s is None:
            s = mask_schedule(c)
        local = s["path_transmission"]*s["idler_suffix"]
        transmission = np.tile(local,MASK_VISITS_PER_COLUMN_STRIP//len(local))
        pumps = staged(pumps,transmission,c["weight_bits"],c.get("quantizer","fixed"),2.)
    return pumps,rotations,signs


@lru_cache(maxsize=2)
def _row_signs(method):
    # A different Golay sequence on the output avoids cancelling the input
    # precode on an identity or diagonal matrix. A fixed LO polarity reads it.
    return np.roll(_input_signs(method)[::-1],19)


@lru_cache(maxsize=40)
def _weak_basis_certificate(n, h):
    """All independent columns through the finite-window, delayed weak sum."""
    rng = np.random.default_rng(1483+n)
    target = rng.normal(size=(n,n))
    _, p = compile_slots(target[:,::-1])
    slots = n//2
    samples = 4*n
    shift = samples//n
    window = samples+(slots-1)*shift
    ts = np.arange(window)%samples
    basis = (np.fft.ifft(np.eye(n), n=samples)*samples)[:,ts]
    frequencies = (np.arange(slots)+.5)/n
    program = p*np.exp(2j*np.pi*np.outer(frequencies,np.arange(2*n-1)))
    phase = np.exp(-2j*np.pi*(n-1)/n)
    final_rotation = np.exp(-2j*np.pi*frequencies[-1]*np.arange(n))
    actual = np.zeros((n,n),complex)
    for k in range(slots):
        if k%h==0:
            stored = np.zeros_like(basis)
        stored += basis*(np.fft.ifft(program[k], n=samples)*samples)[ts]
        if (k+1)%h==0:
            advance = slots-1-k
            first = advance*shift
            bins = np.fft.fft(stored[:,first:first+samples])/samples
            actual += bins[:,n-1:2*n-1]*(phase**advance)*final_rotation
        else:
            stored[:,:-shift] = phase*stored[:,shift:]
            stored[:,-shift:] = 0.
    error = np.max(abs(actual.real-target.T))
    if error>1e-10:
        raise ArithmeticError(f"Finite-window weak Hankel basis error {error:g}.")
    return float(error)


def masked_sources(c, schedule, weighted_norm):
    """Solve the pump, common input/output intensity and finite-LO balance.

    In-guide field per encoded coefficient is sqrt(a)/C; all pump energy is
    charged. For d data copies and L partials per output, m detected photons
    require external unit-tooth photons m*d*L/(a*Tdata*Tcollection).
    """
    size = c.get('size',N)
    d, count = DESIGN, schedule['copies']
    groups = schedule['groups']
    # Sum-tree excess is additional to the field projection 1/sqrt(groups).
    # The 0.05 dB/level baseline is a target, not a fabricated 64-way sorter.
    eta_in = d.input_transmission * db_power(.2+schedule['input_wait_db'])
    eta_col = d.collection * db_power(.2+.05*log2(groups)+schedule['router_db']+schedule['deskew_db'])
    charge = c.get("charge",False)
    optical_groups = 1 if charge else groups
    observations = groups if charge else 1
    if charge:
        eta_col = d.collection*db_power(.3)  # local sorter, no optical partial combiner
    if c.get("cyclic"):
        eta_col *= (.5/c.get('mask_lanes',1))*db_power(.3)  # unit LO norm across the two bands and WDM excess
    eta_pump = d.weight_efficiency*db_power(.2)
    pcoef = weighted_norm/(PUMP_SLOPE*c['slope']*eta_pump)
    clip = c.get('clip',d.clip)
    field_cost_pj = schedule['guard_ratio']*size*SIGNAL_PHOTON_FJ/FJ_PER_PJ*clip**2 / (
        d.laser_efficiency*d.output_transmission)
    input_cost_pj = field_cost_pj*(c.get('input_headroom',clip)/clip)**2
    ccoef = (field_cost_pj+input_cost_pj)*count*optical_groups/(eta_in*eta_col)
    lcoef = observations*size * OUTPUT_PHOTON_FJ/FJ_PER_PJ/d.lo_efficiency
    variance = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2
    variance += d.receiver_electrons_rms**2
    if charge:
        variance = search_charge.variance(observations,d)
    r4 = 4*c['read_rms']**2

    def allocation(u):
        load = 4*c.get('mask_lanes',1) if c.get('cyclic') else 2
        lo = (load+exp(u))/r4
        m = (observations*lo+variance)/(r4*lo-load)
        a = sqrt(ccoef*m/pcoef)*c['pump_scale']
        return a,m,lo

    def optical_cost(u):
        a,m,lo = allocation(u)
        return pcoef*a + ccoef*m/a + lcoef*lo
    fit = minimize_scalar(optical_cost, method='bounded', bounds=(-12., 20.))
    if not fit.success:
        raise ArithmeticError("Optical brightness allocation failed.")
    a, m, lo = allocation(fit.x)
    photons = m*count*optical_groups/(a*eta_in*eta_col)
    parts = schedule['parts']
    # Per-frame overhead is a design allocation. Deskew paths are passive;
    # add 10 uW/path for stabilization and 20 fJ/routed full-band packet. All
    # include one common 2 pJ/vector switch/control allocation.
    rails = dict(pump=pcoef*a, input_comb=input_cost_pj*photons,
                 regenerated_comb=field_cost_pj*photons, phase_reference=lcoef*lo,
                 input_drivers=size*d.driver_fj_per_row/1000,
                 signed_receiver_and_output_driver=size*(d.receiver_fj_per_row+d.driver_fj_per_row)/1000,
                 timing_and_controls=(d.control_mw+.01*(parts['registered_partial_paths']+
                                      parts['incremental_idler_delays'])+.001*(parts['held_samples']-size))/c['rate'],
                 routed_partial_packets=.020*parts['registered_partial_paths']+2.,
                 dual_band_gate=.020*schedule['visits'] if schedule['carry']>1 else 0.)
    if c.get("cyclic"):
        rails["paired_lo_phase_controls"] = .010*parts['paired_lo_phase_settings']/c["rate"]
    if schedule['receiver_share']>1:
        rails['read_bank_steering'] = (.020*schedule['strips'] + .020*size +
            .01*(parts['read_bank_binary_switches']+parts['read_bank_deskew_delays'])/c['rate'])
    if charge:
        rails["signed_charge_steering"] = .020*size*observations
        rails["local_receivers_and_lo_timing"] = (.025*parts["balanced_receivers"]+
                                                  .010*parts["local_lo_delay_selections"])/c["rate"]
    pilot_tone_photons = 0.
    if parts.get('balanced_phase_monitors'):
        # Two out-of-data pilots bracket the *raw* idler band. Equal detected
        # probe/LO intensities m give phase variance (2m+v)/(4m²).
        family_bins = (2*c['width']-1 if c.get('cyclic') else 3*c['width']-2)
        span_hz = c.get('raw_span_thz',(family_bins-1)*.05)*1e12
        phase, timing = _idler_tolerance(c)
        phase_goal = min(sqrt(2)*np.deg2rad(phase),2*np.pi*span_hz*timing*1e-15/sqrt(2))
        # Leave half the variance for drift during a 100 ns servo interval.
        variance_goal = phase_goal**2/2
        pilot_tone_photons = (1+sqrt(1+4*variance_goal*variance))/(4*variance_goal)
        monitor_count = parts['balanced_phase_monitors']
        calibration_per_vector = .01/c['rate']
        photon_pj = OUTPUT_PHOTON_FJ/FJ_PER_PJ
        # A 1% monitor tap injects the references out of band or in dark
        # intervals. The probe rail includes the factor 100 for that tap.
        rails['pilot_probes_and_reference'] = (monitor_count*calibration_per_vector*
            photon_pj*pilot_tone_photons*(1/(.01*.25)+1/.25))
        rails['pilot_receivers_and_servos'] = (
            monitor_count*(.120*calibration_per_vector+.025/c['rate']))
    return dict(a=a, signal=m, reference=lo, port_photons=photons, variance=variance,
                eta_in=eta_in, eta_col=eta_col, rails_pj=rails,pilot_photons_per_tone=pilot_tone_photons)


def _idler_tolerance(c):
    active = c.get('lock')=='pilot'
    return (c.get('idler_phase_deg',.20 if active else 1.),
            c.get('idler_delay_fs',.10 if active else .5))


def _weighted_pumps(pumps, s):
    g = len(s['path_transmission'])
    loss = np.tile(s['path_transmission']*s['idler_suffix'], MASK_VISITS_PER_COLUMN_STRIP//g)
    energy = (abs(pumps)**2).sum(axis=-1)
    n=s['width']
    samples=16*n
    window=(n//2-1)*samples//n
    field=np.fft.ifft(pumps,n=samples,axis=-1)*samples
    energy += np.sum(abs(field[:,:,:window])**2,axis=-1)/samples
    return np.sum(energy/loss)


def pump_power_envelope(c,w,samples_per_tooth=64):
    """Commanded pump power at guide inlets for one matrix repeated at net rate.

    Cutoff and source switch transients are outside this ideal pulse model.
    Per-period field samples use photons per 20 ps and the nominal pump photon
    energy. The launched field is charged for the whole guarded envelope.
    """
    n,g = c['width'],c['reuse']
    s = mask_schedule(c)
    nominal = 2*s['strips']*s['guard_ratio']*np.mean(1/(s['path_transmission']*s['idler_suffix']))
    source = masked_sources(c,s,nominal)
    programmed = _program_for(w,n,c,s)[0]
    loss = np.tile(s['path_transmission']*s['idler_suffix'],MASK_VISITS_PER_COLUMN_STRIP//g)
    photons = programmed*np.sqrt(source['a']/(loss*c['slope']))[None,:,None]/COUPLING
    samples = samples_per_tooth*n
    power_mw = abs(np.fft.ifft(photons,n=samples,axis=-1)*samples)**2*PUMP_PHOTON_FJ/20.
    guard = (n//2-1)*samples_per_tooth
    pulse_pj = (power_mw.sum(axis=-1)+power_mw[:,:,:guard].sum(axis=-1))*20./samples/1000
    hardware_pj = np.zeros((s['strips'],s['banks_per_strip'],s['stages']))
    for k in range(MASK_VISITS_PER_COLUMN_STRIP):
        copy,visit = divmod(k,g)
        hardware_pj[:,copy//s['packed_copies'],visit%s['stages']] += pulse_pj[:,k]
    return dict(max_instantaneous_single_guide_mw=float(power_mw.max()),
                mean_while_packets_on_mw=float(1000*pulse_pj.mean()/(20*s['guard_ratio'])),
                busiest_guide_frame_average_mw=float(hardware_pj.max()*c['rate']),
                all_compute_guides_frame_average_mw=float(pulse_pj.sum()*c['rate']))


@lru_cache(maxsize=48)
def _band_filters(n, samples, grid, cyclic=False):
    """Discrete finite passbands on the full packet including silent edges.

    Each switch's data port spans the original n bins and its idler port
    spans the raw 3n-2 bins. A 0.4 THz flat margin and a two-sided raised-
    cosine amplitude roll-off in the next 0.4 THz allow finite pulses.
    """
    bins = np.fft.fftfreq(grid, 1./samples)
    def band(family):
        outside = np.maximum(-bins, bins-(family-1))
        taper = np.clip((outside-8)/8.,0.,1.)
        return .5+.5*np.cos(np.pi*taper)
    return band(n), band(2*n-1 if cyclic else 3*n-2)


def _walkoff_mix(data,pump,idler,active,pump_hz,idler_hz,pump_dt,idler_dt,steps):
    """Three-wave propagation with pump and idler delays relative to data.

    Symmetric linear half-steps bracket each RK4 nonlinear step. Fixed
    launch/collection timing centers the three fields in the guide.
    """
    def transport(field,phase):
        return np.fft.ifft(np.fft.fft(field,axis=-1)*phase,axis=-1)
    p_half = np.exp(-1j*np.pi*pump_hz*pump_dt/steps)
    c_half = np.exp(-1j*np.pi*idler_hz*idler_dt/steps)
    p_pre = np.exp(1j*np.pi*pump_hz*pump_dt)
    c_pre = np.exp(1j*np.pi*idler_hz*idler_dt)
    a = data
    p = transport(np.broadcast_to(pump,data.shape),p_pre)
    c = transport(idler,c_pre)
    d_const = np.sum(abs(a)**2+abs(c)**2,axis=1)
    p_const = np.sum(abs(p)**2+abs(c)**2,axis=1)
    strength = active/steps
    def derivative(a,p,c):
        return -strength*p.conj()*c,-strength*a.conj()*c,strength*a*p
    for step in range(steps):
        p = transport(p,p_half if step==0 else p_half*p_half)
        c = transport(c,c_half if step==0 else c_half*c_half)
        a1,p1,c1 = derivative(a,p,c)
        a2,p2,c2 = derivative(a+a1/2,p+p1/2,c+c1/2)
        a3,p3,c3 = derivative(a+a2/2,p+p2/2,c+c2/2)
        a4,p4,c4 = derivative(a+a3,p+p3,c+c3)
        a = a+(a1+2*a2+2*a3+a4)/6
        p = p+(p1+2*p2+2*p3+p4)/6
        c = c+(c1+2*c2+2*c3+c4)/6
    p = transport(p,p_half)
    c = transport(c,c_half*c_pre)
    np.testing.assert_allclose(np.sum(abs(a)**2+abs(c)**2,axis=1),d_const,rtol=2e-6,atol=2e-7)
    np.testing.assert_allclose(np.sum(abs(p)**2+abs(c)**2,axis=1),p_const,rtol=2e-6,atol=2e-7)
    return a,c


@lru_cache(maxsize=1)
def _walkoff_certificate():
    """Compare centered weak transport with the exact sinc for a detuned triplet."""
    samples = 128
    t = np.arange(samples)/samples
    f = np.fft.fftfreq(samples,20e-12/samples)
    a = .001*np.exp(2j*np.pi*4*t[None,:])
    p = .001*np.exp(2j*np.pi*26*t)
    _,idler = _walkoff_mix(a,p,np.zeros_like(a),1.,f,f,70e-15,-40e-15,64)
    exact = 1e-6*np.sinc(f[30]*(-40e-15)-f[26]*70e-15)
    error = abs(np.fft.fft(idler)[0,30]/(samples*exact)-1)
    if error>2e-5:
        raise ArithmeticError(f"In-guide walkoff sinc calibration error {error:g}.")
    return float(error)


def masked_fields(c, s, b, w, x, samples, timing_seed, metrics=None):
    n, slots = c['width'], c['width']//2
    pumps, rotations, signs = _program_for(w, n,c,s)
    magnitude = sqrt(b['port_photons']*b['eta_in']/s['copies'])
    g = c['reuse']
    assert samples >= 2*(3*n-2), "Time grid must include off-band generated light."
    active = sqrt(c['slope'])*COUPLING
    weights = np.sqrt(b['a']/(s['path_transmission']*s['idler_suffix']))/active
    phase_rng = np.random.default_rng(timing_seed)
    residual_phase = phase_rng.normal(
        0., np.deg2rad(c.get('path_phase_deg',1.)), (s['strips'],MASK_VISITS_PER_COLUMN_STRIP))
    hardware_shape = (s['strips'],s['banks_per_strip'],s['stages'])
    phase_std, timing_std = _idler_tolerance(c)
    idler_phase = phase_rng.normal(0.,np.deg2rad(phase_std),hardware_shape)
    idler_timing = phase_rng.normal(0.,timing_std*1e-15,hardware_shape)
    # Separate relative tooth-setting perturbations are available for margin
    # studies. The baseline takes the externally supplied pump fields as given.
    if c.get('pump_amplitude_rms',0.) or c.get('pump_tooth_phase_deg',0.):
        real_error = phase_rng.normal(0.,c.get('pump_amplitude_rms',0.),pumps.shape)
        phase_error = phase_rng.normal(0.,np.deg2rad(c.get('pump_tooth_phase_deg',0.)),pumps.shape)
        pumps = pumps*(1+real_error)*np.exp(1j*phase_error)
        if metrics is not None:
            metrics['actual_weight_norm']=float(_weighted_pumps(pumps,s))
    # A residual delay remains on the recirculating data after locking the data
    # center phase. The accumulator has a separate assumed scalar path error.
    shift = samples//n
    occupied = samples+(slots-1)*shift
    # Padding represents dark time around a guarded 20 ps Fourier window.
    # The fine audit grid also doubles the temporal padding to check wraparound.
    grid = (3 if samples>8*n else 2)*samples
    left = (grid-occupied)//2
    pulse = slice(left, left+occupied)
    run_index = np.arange(occupied)%samples
    frequencies = np.fft.fftfreq(grid,20e-12/samples) - (n-1)/2*50e9
    cyclic = c.get("cyclic",False)
    idler_offset_hz = frequencies-(n-1)*(25e9 if cyclic else 50e9)
    pump_offset_hz = frequencies if cyclic else frequencies-(n-1)*25e9
    p_walk = c.get('pump_walkoff_fs',0.)*1e-15
    c_walk = c.get('idler_walkoff_fs',0.)*1e-15
    pump_bins = n if cyclic else 2*n-1
    idler_bins = 2*n-1 if cyclic else 3*n-2
    phase_spread = 2*np.pi*25e9*((pump_bins-1)*abs(p_walk)+(idler_bins-1)*abs(c_walk))
    walk_steps = max(8,ceil(phase_spread/.20))
    if samples>8*n:
        walk_steps *= 2
    data_filter, idler_filter = _band_filters(n,samples,grid,cyclic)
    phase_slip = np.exp(-2j*np.pi*frequencies*c.get('return_delay_fs',.5)*1e-15)
    ramp_phase = 1. if cyclic else np.exp(-2j*np.pi*(n-1)/n)
    signal = np.zeros((len(x), N), dtype=complex)
    perpendicular = np.zeros_like(signal) if cyclic else None
    partial_power = np.zeros(signal.shape) if c.get("charge") else None
    raw_energy = np.zeros(3)
    max_data_depletion = 0.
    for strip in range(s['strips']):
        source = signs[strip*n:(strip+1)*n] * x[:,strip*n:(strip+1)*n]*magnitude
        initial = np.zeros((len(x),grid),complex)
        initial[:,pulse] = (np.fft.ifft(source, n=samples)*samples)[:,run_index]
        for k in range(MASK_VISITS_PER_COLUMN_STRIP):
            visit = k % g
            if visit == 0:
                data = initial.copy()
            pump = np.zeros(grid,complex)
            pulse_field = np.fft.ifft(pumps[strip,k], n=samples)*samples
            pump[pulse] = pulse_field[run_index]*weights[visit]*np.exp(1j*residual_phase[strip,k])
            if p_walk or c_walk:
                state = np.zeros_like(data) if k%s['carry']==0 else accumulated
                steps = walk_steps
                while True:
                    try:
                        transmitted,idler = _walkoff_mix(data,pump,state,active,pump_offset_hz,
                            idler_offset_hz,p_walk,c_walk,steps)
                        break
                    except AssertionError:
                        if steps>=128:
                            raise
                        steps *= 2
            elif k % s['carry'] == 0:
                transmitted, _, idler = empty_idler_mix(data, pump, active)
            else:
                # Occupied idler: integrate all three complex amplitudes.
                # Scale fields into the archived single-triplet convention.
                scale = sqrt(c['slope'])
                steps = 8 if samples == 8*n else 16
                while True:
                    try:
                        transmitted, idler = mix(data*scale,pump*scale,accumulated*scale,steps)
                        break
                    except AssertionError:
                        if steps>=128:
                            raise
                        steps *= 2
                transmitted /= scale
                idler /= scale
            max_data_depletion = max(max_data_depletion, float(np.max(
                1.-np.sum(abs(transmitted)**2,axis=1)/np.maximum(np.sum(abs(data)**2,axis=1),1e-30))))
            if (k+1)%s['carry']==0:
                # Only one 20 ps period is read. The guard maintains overlap
                # for the earlier idlers at every Fourier-mask advance.
                advance = slots-1-(k%slots)
                start = left+advance*shift
                gen = np.fft.fft(idler[:,start:start+samples])/samples
                block = k//slots
                rows = slice(block*n,(block+1)*n)
                rotation = (ramp_phase**advance)*rotations[-1]
                if cyclic:
                    selected,orthogonal = search_circulant.fold(gen,n)
                    perpendicular[:,rows] += orthogonal*rotation
                    in_band = np.sum(abs(gen[:,:2*n-1])**2)
                else:
                    selected = gen[:,n-1:2*n-1]
                    in_band = np.sum(abs(selected)**2)
                raw_energy += [in_band, np.sum(abs(gen)**2),np.sum(abs(idler)**2)/samples]
                signal[:,rows] += selected*rotation
                if partial_power is not None:
                    partial_power[:,rows] += abs(selected)**2
            else:
                # Relative to the data, advance the full SFG family by T/n and
                # register its carrier so the resulting ramp is exp(2 pi i r/n).
                hop = s['path_transmission'][visit+1]/s['path_transmission'][visit]
                port = (strip,(k//g)//s['packed_copies'],visit%s['stages'])
                residual = np.exp(-2j*np.pi*idler_offset_hz*idler_timing[port])
                idler = np.fft.ifft(np.fft.fft(idler)*idler_filter*residual)
                carrier = ramp_phase*np.exp(1j*idler_phase[port])
                accumulated = np.roll(idler,-shift,axis=-1)*(carrier*sqrt(hop*db_power(s['idler_hop_db'])))
            if visit+1<g:
                hop = sqrt(s['path_transmission'][visit+1]/s['path_transmission'][visit])
                band = data_filter
                if (visit+1) % s['stages'] == 0:
                    band = band*phase_slip
                transmitted = np.fft.ifft(np.fft.fft(transmitted)*band)
                data = hop*transmitted
    if s['receiver_share']>1:
        # A shared receiver adds a phase-registered TDM row-bank path.
        centers = phase_rng.normal(0.,np.deg2rad(c.get('path_phase_deg',1.)),s['strips'])
        delays = phase_rng.normal(0.,c.get('return_delay_fs',.5)*1e-15,s['strips'])
        local_hz = (np.arange(n)-(n-1)/2)*50e9
        correction = np.exp(1j*(centers[:,None]-2*np.pi*delays[:,None]*local_hz)).ravel()
        signal *= correction
        if cyclic:
            perpendicular *= correction
    # sqrt(eta_col/L) accounts for filter/detector/sum tree; report z in
    # unit-result fields for the existing reference-balanced receiver.
    optical_groups = 1 if c.get("charge") else s["groups"]
    z = signal*sqrt(b['eta_col']/(optical_groups*b['signal']))
    if c.get('output_signs','none')!='none':
        z *= _row_signs(c['output_signs'])
    if metrics is not None:
        bright = (signal*np.exp(-1j*np.deg2rad(c.get('lo_deg',1.)))).real
        metrics['useful_extracted_fraction'] = float(np.sum(bright**2)/(s['groups']*max(raw_energy[2],1e-30)))
        metrics['read_window_fraction'] = float(raw_energy[1]/max(raw_energy[2],1e-30))
        if partial_power is not None:
            metrics["partial_power"] = partial_power*b["eta_col"]/b["signal"]
            metrics["charge_groups"] = s["groups"]
        if cyclic:
            metrics["orthogonal_z"] = perpendicular*sqrt(b["eta_col"]/(s["groups"]*b["signal"]))
            metrics['useful_extracted_fraction'] *= .5
    return z, float(raw_energy[0]/max(raw_energy[1],1e-30)), max_data_depletion


class _Receiver:
    def __init__(self, source):
        self.signal = source['signal']
        self.reference = source['reference']


def read_masked(z,c,receiver,rng,metrics):
    if c.get("charge"):
        return search_charge.observe(z,DESIGN,receiver,rng,c.get("lo_deg",1.),metrics)
    if c.get("cyclic"):
        return search_circulant.observe(z,DESIGN,receiver,rng,c.get("lo_deg",1.),metrics["orthogonal_z"])
    return observe(z,DESIGN,receiver,rng,c.get("lo_deg",1.))


def receiver_calibration(c,z,ideal,receiver,rng,metrics):
    """Freeze one scalar or a measured gain and LO angle per 16 output teeth."""
    if not c.get('block_calibration'):
        measured = (z*np.exp(-1j*np.deg2rad(c.get('lo_deg',1.)))).real
        return np.sum(measured*ideal)/np.sum(measured**2),1.
    # Eight finite Poisson/electronic replicates in each quadrature on only the
    # independent calibration matrix. A common gain/angle within each short
    # band permits averaging across wavelengths while following broad tilt.
    ix = read_masked(z,dict(c,lo_deg=0.),receiver,rng,metrics)[:8].mean(axis=0)
    qx = read_masked(z,dict(c,lo_deg=90.),receiver,rng,metrics)[:8].mean(axis=0)
    gain = np.zeros(N)
    rotation = np.zeros(N,dtype=complex)
    for left in range(0,N,16):
        group = slice(left,left+16)
        predictors = np.stack((ix[:,group].ravel(),qx[:,group].ravel()),axis=1)
        coeff,_,_,_ = np.linalg.lstsq(predictors,ideal[:,group].ravel(),rcond=None)
        gain[group] = np.linalg.norm(coeff)
        rotation[group] = (coeff[0]-1j*coeff[1])/gain[left]
    return gain,rotation


def masked_evaluate(c, seed, audit):
    s, n = mask_schedule(c), c['width']
    clip = c.get('clip',DESIGN.clip)
    roots = np.random.SeedSequence(seed).spawn(3)
    receiver_rng, path_rng = map(np.random.default_rng, roots[1:])
    path_seed = int(path_rng.integers(2**31))
    # Use the known ensemble tap norm for hardware allocation and price the
    # actual waveform's loss-weighted pump delivery for every test program.
    nominal_norm = (2*s['strips'])*s['guard_ratio']*np.mean(1/(s['path_transmission']*s['idler_suffix']))
    b = masked_sources(c, s, nominal_norm)
    receiver = _Receiver(b)
    count, vectors = (8,12) if audit else (1,3)
    samples = 8*n
    energy, noise_sse, target_ss, in_band, depletions,det_sse,clip_sse = [],[],[],[],[],[],[]
    useful, window_fractions = [], []
    for index in range(-1,count):
        cal_vectors = 12 if c.get('block_calibration') else vectors
        w, x = dense_case(14028,0,cal_vectors) if index<0 else dense_case(seed,index,vectors)
        ideal = x@w.T
        metrics = {}
        z, got, depletion = masked_fields(c, s, b, w, x, samples, path_seed,metrics)
        if index<0:
            gain,rotation = receiver_calibration(c,z,ideal,receiver,receiver_rng,metrics)
            continue
        if audit and index == 0:
            fine, _, _ = masked_fields(c,s,b,w,x[:1],2*samples,path_seed)
            refined = float(np.linalg.norm(fine-z[:1])/np.linalg.norm(ideal[:1]))
            if refined > .002:
                raise ArithmeticError(f"Refine masked waveform grid ({refined:.3%}).")
        if c.get('block_calibration'):
            lo_phase = np.exp(-1j*np.deg2rad(c.get('lo_deg',1.)))
            original = np.sum((z*lo_phase).real**2)
            metrics['useful_extracted_fraction'] *= np.sum((z*rotation*lo_phase).real**2)/max(original,1e-30)
        z = z*rotation
        charge = read_masked(z,c,receiver,receiver_rng,metrics)
        emitted = np.clip(gain*charge+receiver_rng.normal(0.,DESIGN.output_field_error,charge.shape),
                          -clip,clip)
        noise_sse.append(float(np.sum((emitted-ideal)**2)/len(charge)))
        target_ss.append(float(np.sum(ideal**2)))
        det = gain*(z*np.exp(-1j*np.deg2rad(c.get('lo_deg',1.)))).real
        det_sse.append(np.sum((det-ideal)**2))
        clip_sse.append(np.sum((np.clip(ideal,-clip,clip)-ideal)**2))
        pumps = _program_for(w,n,c,s)[0]
        actual_norm = metrics.get('actual_weight_norm')
        if actual_norm is None:
            actual_norm = _weighted_pumps(pumps,s)
        energy.append(float(actual_norm/nominal_norm))
        in_band.append(got)
        depletions.append(depletion)
        useful.append(metrics['useful_extracted_fraction'])
        window_fractions.append(metrics['read_window_fraction'])
    rails = b['rails_pj'].copy()
    rails['pump'] *= max(energy)
    if c.get('block_calibration'):
        # Recalibration on one fixed 12-vector pattern per million payloads,
        # with eight reads in each quadrature, prices all illumination/IO.
        rails['receiver_calibration'] = sum(rails.values())*192/1e6
    fj = sum(rails.values()) * FJ_PER_PJ / MACS
    # Every guard is shorter than one complete period, so its nonnegative
    # pump energy is bounded by the complete period. Fourier Parseval fixes
    # the unweighted norm for every unit-row-norm W; a weighted program only
    # improves its weighted unconstrained-period norm at identical coefficients.
    worst_cost_norm = 4*s['strips']/np.min(s['path_transmission']*s['idler_suffix'])
    kernel = _triplet_transfer(n,c.get('cyclic',False),c.get('pump_walkoff_fs',0.),
                               c.get('idler_walkoff_fs',0.))
    if c.get('walkoff_equalization'):
        worst_cost_norm /= np.min(abs(kernel))**2
    extra_cal = 1+192/1e6 if c.get('block_calibration') else 1.
    def program_energy(norm):
        delta = b['rails_pj']['pump']*norm/nominal_norm-rails['pump']
        return fj+extra_cal*delta*FJ_PER_PJ/MACS
    rms = sqrt(sum(noise_sse)/sum(target_ss))
    family = ('Coherently accumulated SFG Hankel sum' if s['carry']>1 else
              'Phase-masked full-output SFG Hankel sum')
    width_class = '6.5 THz pump envelope' if n<=64 else '12.7 THz pump stretch'
    lock = ('two-pilot idler lock' if s['parts'].get('balanced_phase_monitors') else 'baseline idler stability')
    supply = ('bounded isolated input' if c.get('input_headroom',clip)<clip else 'equal headroom')
    result = dict(architecture=family,
                  regime=f"{c['slope']:g}x SFG at 20 ps, native complex pump, {width_class}, {lock}, {supply}",
                  universal=True, boundary='isolated', rate_gvec_s=c['rate'], energy_fj_mac=fj,
                  rms=rms, rms_worst=float(np.sqrt(np.array(noise_sse)/target_ss).max()),
                  clip=clip, compiler=c.get('compiler','fourier'), input_signs=c.get('signs','random'),
                  input_headroom=c.get('input_headroom',clip), output_signs=c.get('output_signs','none'),
                  guides=s['guides'], parts=s['parts'], feasible=True, precision_basis='propagation',
                  matrix_count=count, calibration_seed=14028, visits=s['visits'], spectral_teeth=2*n-1,
                  spectral_span_thz=(2*n-2)*.05, slot_spacing_ps=s['pitch_ps'],
                  pump_source_union_span_thz=(N+n-2)*.05,
                  raw_idler_bins=3*n-2, raw_idler_span_thz=(3*n-3)*.05,
                  minimum_switch_settle_ps=160., max_output_deskew_ns=s['max_deskew_ns'],
                  idler_carrier_rms_deg=_idler_tolerance(c)[0], idler_timing_rms_fs=_idler_tolerance(c)[1],
                  in_guide_pump_walkoff_fs=c.get('pump_walkoff_fs',0.),
                  in_guide_idler_walkoff_fs=c.get('idler_walkoff_fs',0.),
                  min_weak_triplet_field=float(np.min(abs(kernel))),
                  weak_triplet_equalization=bool(c.get('walkoff_equalization')),
                  pilot_photons_per_tone=b['pilot_photons_per_tone'],
                  max_copy_launch_wait_ns=s['max_launch_wait_ns'], return_time_ps=s['flight_ps'],
                  worst_partial_route_db=s['router_db']+s['deskew_db'],
                  idler_gate_rolloff_each_edge_thz=.4, idler_gate_flat_margin_each_edge_thz=.4,
                  actual_sections_per_bank=s['stages'], actual_laps=s['laps'],
                  partials_per_output=s['groups'], internal_idler_visits=s['carry'],
                  row_tiles_per_receiver_bank=s['receiver_share'],
                  receiver_bank_max_wait_ns=s['receiver_max_wait_ns'],
                  comb_envelope_ps=20*s['guard_ratio'],
                  guide_tmac_s=MACS*c['rate']/1000/s['guides'], idler_family_in_band=float(np.mean(in_band)),
                  measured_quadrature_fraction_of_all_extracted_idler=float(np.mean(useful)),
                  read_window_fraction_of_all_extracted_idler=float(np.mean(window_fractions)),
                  max_data_depleted=max(depletions), calibrated_gain=float(np.mean(gain)), rails_pj=rails,
                  measured_block_calibration=bool(c.get('block_calibration')),
                  max_lo_correction_deg=float(np.max(abs(np.angle(rotation,deg=True)))),
                  forecast_port_photons=b['port_photons'], independent_mac_per_transit=MACS/s['visits'],
                  pre_read_deterministic_rms=sqrt(sum(det_sse)/sum(target_ss)),
                  ideal_clipping_rms=sqrt(sum(clip_sse)/sum(target_ss)),
                  weight_program_real_values=2*s['visits']*(2*n-1),
                  ideal_unit_rownorm_energy_upper_fj_mac=program_energy(worst_cost_norm),
                  weight_load_fj_mac_per_fj_per_real_setting=2*s['visits']*(2*n-1)/MACS,
                  notes="Arbitrary real matrix by half-Fourier masked Hankel tiles. Coherent partial-field "
                        "sum includes normalized projection, both combs, signed readout/driver and native "
                        "output. Guarded input, pump and output packets price fixed physical delays that "
                        "register Fourier slopes across partials. A stored idler and fixed intervisit advance "
                        "are used when carry > 1. Data and raw-idler returns pass finite band filters. "
                        "Flat transfer, matched-mode SFG slope, 0.2 dB/hop and return, additional 0.10 dB/"
                        "idler hop, 0.05 dB/tree level, 10 uW/path and 20 fJ/routed partial are targets. "
                        "Input/weight upstream memory DMA omitted.")
    if c.get("charge"):
        result.update(architecture="Full-output SFG Hankel partials with signed charge accumulation",
                      optical_output_deskew_ns=0.,worst_partial_route_db=.3,
                      notes="Local homodynes capture each partial with a registered LO. "
                            "One kT/C reset per frame, independent input electronics per observation. "
                            "One 20 fJ signed-current steering event per row partial, 25 uW per local "
                            "receiver and 10 uW per LO delay selection. These are engineering targets. "
                            "Partial-field projection efficiency is given as the equivalent coherent "
                            "readout fraction; local receivers observe each partial separately.")
    if c.get("cyclic"):
        result.update(architecture="SFG circular convolution with two-band signed readout",
                      regime=f"{c['slope']:g}x SFG at 20 ps, native circular pump",
                      spectral_teeth=n, spectral_span_thz=(n-1)*.05, pump_source_union_span_thz=(N-1)*.05,
                      raw_idler_bins=2*n-1,raw_idler_span_thz=(2*n-2)*.05,
                      weight_program_real_values=2*s['visits']*n,weight_load_fj_mac_per_fj_per_real_setting=1.,
                      notes="All linear-convolution products enter one of two raw bands. Read the normalized "
                            "difference using paired LO teeth, including orthogonal-mode shot noise, "
                            "0.3 dB extra WDM loss and 10 uW per additional relative-phase setting. "
                            "Matched broadband conversion, fixed phase and fresh compiled optical weights assumed.")
    if audit:
        result['grid_refinement'] = refined
        if c.get('pump_walkoff_fs') or c.get('idler_walkoff_fs'):
            result['weak_triplet_sinc_relative_error'] = _walkoff_certificate()
        certificate = search_circulant.certificate if c.get("cyclic") else _weak_basis_certificate
        result['weak_basis_max_abs_error'] = certificate(n,s['carry'])
        stress = {}
        cases = challenge_cases(seed)
        repeated, pair = cases['aligned_and_cancelling']
        cases['in_range_alignment'] = (repeated,pair*2.5/sqrt(N))
        for name, (w, x) in cases.items():
            ideal = x@w.T
            metrics = {}
            z, _, _ = masked_fields(c,s,b,w,x,samples,path_seed,metrics)
            z *= rotation
            phase = np.exp(-1j*np.deg2rad(c.get('lo_deg',1.)))
            det = np.clip(gain*(z*phase).real,-clip,clip)
            charge = read_masked(z,c,receiver,receiver_rng,metrics)
            emitted = np.clip(gain*charge+receiver_rng.normal(0.,DESIGN.output_field_error,charge.shape),
                              -clip,clip)
            residual = emitted-ideal
            usable = abs(ideal)<=clip
            def ratio(errors, target):
                return sqrt(np.sum(errors**2)/(len(errors)*max(np.sum(target**2),1e-30)))
            stress[name] = dict(rms=ratio(residual,ideal),
                                in_range_abs_rms=float(np.sqrt(np.mean(residual[:,usable]**2))),
                                max_target=float(abs(ideal).max()))
            norm = metrics.get('actual_weight_norm')
            if norm is None:
                norm = _weighted_pumps(_program_for(w,n,c,s)[0],s)
            stress[name]['energy_fj_mac'] = program_energy(norm)
            if name=='aligned_and_cancelling':
                keep = np.linalg.norm(w,axis=1)>0
                result['aligned_expected']=sqrt(N)
                result['aligned_mean_emitted']=float(np.mean(abs(det[0,keep])))
                result['cancel_abs_rms']=float(np.sqrt(np.mean(det[1]**2)))
                result['cancel_full_chain_abs_rms']=float(np.sqrt(np.mean(emitted[:,1]**2)))
            if name=='singular_repeated_and_zero_rows':
                stress[name]['zero_row_abs_rms']=float(np.sqrt(np.mean(emitted[:,:,0]**2)))
            if name=='in_range_alignment':
                keep = np.linalg.norm(w,axis=1)>0
                stress[name]['aligned_target']=2.5
                stress[name]['aligned_mean_abs_emitted']=float(np.mean(abs(emitted[:,0,keep])))
        result['challenge_cases']=stress
    return result


def _serial_point(c):
    """Native-band extraction after even depth with same field scale as input."""
    if c['kind'] not in ('fwm','dfg') or DEPTH % c['sections'] or c['rate'] not in RATES:
        raise ValueError("Use an archived serial kind, a divisor of 66 sections, and a valid rate.")
    sections = c['sections']
    laps = DEPTH // sections
    frame_ps = 1000/c['rate']
    banks = max(1, ceil(laps*100/frame_ps))
    effective_frame = banks*frame_ps
    pitch = effective_frame/laps
    flight = pitch + effective_frame * max(0, ceil((260*sections+60-pitch)/effective_frame))
    phase_stages = np.arange(DEPTH)
    return_loss = (phase_stages+1) % sections == 0
    return_loss[-1] = False
    propagation = db_power(.2 + .2*return_loss)
    guides = sections*banks
    pump, ref = c['pump_mw']*.001, c['ref_mw']*.001
    fwm = c['kind']=='fwm'
    family_q = ETA * pump*ref/(.05**2) if fwm else c.get('kappa_per_w',2.)*pump
    kept = family_q*N/(2*N-1)
    q = kept*propagation
    # The control screen is deliberately limited to the archived small-signal
    # balanced accounting range. Beyond q>=1 it requires a separate power/gain
    # and spontaneous light calculation instead of clipping the transfer.
    if min(q) <= 0 or max(q) >= 1:
        raise ValueError("Signal-restoring amplifier model requires 0<q<1.")
    circ = c['packet_pj']
    rate, d = c['rate'], DESIGN
    external = circ/d.input_transmission
    rails = dict(weight_source=DEPTH*20*pump/.095/.95,
                 optical_reference=DEPTH*24*ref/.40/.95 if fwm else 0.,
                 stage_restoration= np.sum((1-q)*circ)/SOA/.95,
                 extraction=(external/d.output_transmission-circ)/SOA/.95,
                 initial_comb=external*d.clip**2/(d.laser_efficiency*d.output_transmission),
                 input_drivers=N*d.driver_fj_per_row/1000,
                 routing_and_control=5/rate+2.)
    stages_noise = 1+(NF/q-1)/2.
    balanced_noise = sqrt(stages_noise.sum()*N*PHOTON_PJ/circ)
    parts = dict(nonlinear_guides=guides, pump_injection_ports=guides,
                 pump_comb_sources=banks, reference_sources=banks if fwm else 0,
                 input_comb_sources=1, simultaneous_pump_programmers=guides,
                 active_pump_controls=2*(2*N-1)*guides, idler_band_filters=guides,
                 optical_restoring_amplifiers=guides, input_and_dump_switches=banks,
                 input_data_modulators=N, native_output_modulators=0,
                 coherent_native_output_mux=1)
    return dict(guides=guides, parts=parts, rails_pj=rails, q=q, kept=kept,
                family_q=family_q, delay_factor=return_loss, frame_ps=frame_ps,
                flight_ps=flight, pitch_ps=pitch, data_port_pj=external,
                balanced_noise=balanced_noise, optical_bands=(4 if fwm else 3))


def serial_evaluate(c, seed, audit):
    s = _serial_point(c)
    fj = sum(s['rails_pj'].values())*FJ_PER_PJ/MACS
    fwm = c['kind']=='fwm'
    result = dict(architecture=f"Serial full-output {'FWM' if fwm else 'DFG'} Hankel product",
                  regime=("archived 0.468 family FWM at 50/50 mW" if fwm else
                          f"archived DFG {c.get('kappa_per_w',2.):g} W^-1 single-triplet slope"),
                  universal=False, boundary='isolated', rate_gvec_s=c['rate'],
                  energy_fj_mac=float(fj), rms=None, guides=s['guides'], parts=s['parts'],
                  feasible=True, precision_basis='screen', matrix_count=0, visits=DEPTH,
                  spectral_teeth=2*N-1, spectral_span_thz=12.7,
                  balanced_factor_noise_rms=s['balanced_noise'],
                  slot_spacing_ps=s['pitch_ps'], idler_family_in_band=N/(2*N-1),
                  balanced_retained_signal_power=s['kept'], rails_pj=s['rails_pj'],
                  guide_tmac_s=MACS*c['rate']/1000/s['guides'],
                  notes="66 visits suffice for generic complex targets with unrestricted complex taps. "
                        "Each factor retains 128 outputs, balanced program screening uses 128/255 of the "
                        "family power. Fully charged native-band optical read including initial signed encoding, "
                        "separate reference for FWM, and restoration. Strong-signal distortion, programmed "
                        "factor conditioning and amplifier noise depend on the supplied factor sequence.")
    if audit:
        result.update(_serial_validation(c, s, seed))
    return result


@lru_cache(maxsize=3)
def _factor_program(seed):
    return initial_factors(seed, width=N, depth=DEPTH)['perturbed']


def _serial_validation(c,s,seed):
    from hankel_fwm_stress import phase_matched_output
    from hankel_product_dfg import dfg_output
    factors = _factor_program(216)
    norm = np.linalg.norm(factors,axis=1)
    gain = np.exp(np.log(norm).mean())/sqrt(s['family_q'])
    ij = np.add.outer(np.arange(N),np.arange(N))
    mats = factors[:,ij]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(12,N))
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    truth = x
    for h in mats:
        truth = truth @ h.T

    def run(probes,samples,steps):
        data = sqrt(c['packet_pj']/20)*probes
        pump_energy = sqrt(c['pump_mw']/1000)
        for visit,(p,unit) in enumerate(zip(factors,norm)):
            pump = np.fft.ifft(p/unit,n=samples)*samples*pump_energy
            waveform = np.fft.ifft(data,n=samples)*samples
            if c['kind']=='fwm':
                idler, residual = phase_matched_output(np.broadcast_to(pump,waveform.shape),
                                                      waveform,
                                                      sqrt(c['ref_mw']/1000), steps)
                if residual>1e-5:
                    raise ArithmeticError("FWM photon-balance test failed.")
            else:
                idler = dfg_output(pump,waveform,c.get('kappa_per_w',2.),steps)
            data = np.fft.fft(idler)[:,:N]*gain/samples
            if s['delay_factor'][visit]:
                relative_hz = (np.arange(N)-(N-1)/2)*50e9
                data *= np.exp(-2j*np.pi*relative_hz*c.get('return_delay_fs',.5)*1e-15)
        return data / sqrt(c['packet_pj']/20)

    z = run(x,2048,32)
    fine = run(x[-1:],4096,64)
    refinement = float(np.linalg.norm(fine-z[-1:])/np.linalg.norm(truth[-1:]))
    if refinement > .001:
        raise ArithmeticError("Serial Hankel propagation did not converge.")
    coeff = np.vdot(z[:6],truth[:6])/np.vdot(z[:6],z[:6])
    det = float(np.linalg.norm(coeff*z[6:]-truth[6:])/np.linalg.norm(truth[6:]))
    # Keep error components separate: balanced-factor ASE and held-out bright
    # wave errors of a supplied *factor-generated* target are different models.
    return dict(precision_basis='propagation', planted_deterministic_rms=det,
                matrix_count=1, scalar_gain_abs=float(abs(coeff)), grid_refinement=refinement,
                native_output_error_unfitted=float(np.linalg.norm(z[6:]-truth[6:])/np.linalg.norm(truth[6:])))


def evaluate(config, seed):
    return (masked_evaluate(config,seed,False) if config['kind']=='masked'
            else serial_evaluate(config,seed,False))


def validate(config, seed):
    return (masked_evaluate(config,seed,True) if config['kind']=='masked'
            else serial_evaluate(config,seed,True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=1123)
    parser.add_argument('--config',help="One JSON config dict; otherwise draw a proposal.")
    parser.add_argument('--validate',action='store_true')
    args = parser.parse_args()
    c = json.loads(args.config) if args.config else propose(np.random.default_rng(args.seed))
    output = (validate if args.validate else evaluate)(c,args.seed)
    print(json.dumps(dict(config=c,result=output),sort_keys=True,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
