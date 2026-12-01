"""Exact local complex pump programmer for sparse native DFG combs.

Each native rail uses an identical ordered set of integer carrier addresses.
All M by M rail pairs interact. The terminal spectral filter is part of the
candidate. Bounds in this module do not count as loaded field evidence.
"""
from functools import lru_cache
import math
import numpy as np


@lru_cache(maxsize=8192)
def chart(addresses):
    bins = np.asarray(addresses, dtype=int)
    sums = bins[:, None] + bins
    pairs = [np.nonzero(sums == q) for q in range(2*int(bins[-1])+1)]
    return [(q, r, c) for q, (r, c) in enumerate(pairs) if len(c)]


def program_map(addresses, visits, delay_step, loss=None):
    """Solve each repeated-sum collision on its occupied native output teeth."""
    bins = np.asarray(addresses)
    orders = np.arange(visits)
    signal_phase = np.exp(2j*np.pi * np.outer(bins, orders) * delay_step)
    weights = np.ones(visits) if loss is None else np.asarray(loss)
    impulse = []
    expected_energy = 0.
    for q, r, c in chart(addresses):
        h = signal_phase[c] * weights
        if len(c) > visits:
            return None
        gram = h @ h.conj().T
        try:
            dual = np.linalg.solve(gram, h).conj().T
        except np.linalg.LinAlgError:
            return None
        if np.max(np.abs(h @ dual - np.eye(len(c)))) > 2e-8:
            return None
        impulse.append((q, r, c, dual))
        expected_energy += np.vdot(dual, dual).real
    return impulse, float(expected_energy)


def masks(matrix, addresses, visits, delay_step, loss=None):
    design = program_map(addresses, visits, delay_step, loss)
    if design is None:
        raise ValueError("No exact pump program for these collisions and delay orders")
    result = np.zeros((visits, 2*addresses[-1]+1), complex)
    for q, r, c, dual in design[0]:
        result[:, q] = dual @ matrix[r, c]
    return result


def weak_basis(addresses, visits, step, seed=649):
    k = len(addresses)
    b = np.asarray(addresses)
    p = np.arange(2*b[-1]+1)
    raw = np.arange(-b[-1], 2*b[-1]+1)
    addr = raw[:,None]+b
    valid = (addr >= 0) & (addr < len(p))
    values = []
    rng = np.random.default_rng(seed)
    for _ in range(2):
        w = rng.normal(size=(k,k))
        h = masks(w, addresses, visits, step)
        ph = np.exp(2j*np.pi*step*np.outer(np.arange(visits),b))
        t = np.sum(h[:,addr.clip(0,p[-1])]*ph[:,None,:], axis=0)*valid
        native = t[np.searchsorted(raw,b)]
        exterior = np.sum(abs(t)**2) - np.sum(abs(native)**2)
        values.append((w, native, max(0., exterior/np.sum(abs(native)**2))))
    a,bv = values
    return dict(single=max(np.max(abs(x[0]-x[1])) for x in values),
                cascade=np.max(abs(bv[1]@a[1].conj()-bv[0]@a[0])),
                raw_exterior_to_native_power=max(a[2],bv[2]))


@lru_cache(maxsize=8192)
def selector(addresses, minimum_fsr=None):
    """Hierarchy of cyclic small routers; number of populated lower-digit branches.

    The final band edge selects one FSR. q >= largest occupied tooth + 1.
    At each level an AWGR demultiplexes one digit. Its reciprocal synthesizes
    the surviving branches after a common delay; complementary paths are dumped.
    """
    best = None
    for a in range(2,9):
        for b in range(1,9):
            for c in (1,2,4,8):
                if a*b*c < (minimum_fsr or addresses[-1]+1):
                    continue
                lower = {j%a for j in addresses}
                lower2 = {j%(a*b) for j in addresses}
                count = 1 + (len(lower) if b>1 else 0) + (len(lower2) if c>1 else 0)
                depth = 1+int(b>1)+int(c>1)
                # Currency is small-router counts with radix-dependent sites.
                proxy = a*(a-1) + (len(lower)*b*(b-1) if b>1 else 0) + (len(lower2)*c*(c-1) if c>1 else 0)
                key = (depth, count, proxy, a*b*c)
                if best is None or key < best[0]:
                    best = (key, dict(radices=[v for v in (a,b,c) if v>1], devices=2*count,
                                      path_devices=2*depth, fsr_teeth=a*b*c, radix_site_proxy=2*proxy))
    return None if best is None else best[1]


HPJ = 6.62607015e-34*299792458/1.54e-6*1e12

def estimate(m, addresses, v, step, hardware):
    k = len(addresses)
    n = m*k
    total = m*v
    c = hardware
    port = selector(addresses) if tuple(range(k))!=addresses else dict(radices=[],devices=0,path_devices=0,fsr_teeth=k,radix_site_proxy=0)
    if port is None:
        return None
    site = c['guide_site']*m + m*.80 + m*c['router_site']*port['devices']
    port_loss = c['port_db'] + port['path_devices']*c['router_db'] + (3.0103 if port['devices'] else 0)
    trans = 10**(-(port_loss+(total-1)*c['lap_db'])/20)
    data = program_map(addresses,v,step)
    if data is None: return None
    gain = 10**(c['gain_db']/10)
    spectral_ratio = data[1]/k**2
    cold = n*spectral_ratio / (gain*trans**2*c['slope']*.25)
    u = c.get('u_ret', .84)
    r = 10**(-c['return_db']/20)
    reads = c['reads']
    refill = 1. if reads==1 else (1+(reads-1)*(1-u*r)**2)/(reads*(1-u*u))
    pump = cold*refill
    amp = n*HPJ*((1-1/gain)*c['bright']+c.get('nsp',1.)*(gain-1))/.121
    slots = total+(m if m>1 else 0)+1
    issue = slots*c['slot_ps']
    rate = 1000/issue
    tops = 2*n*n*rate/1000
    return dict(native_width=n, modes=m, teeth=k, visits_per_block=v, visits_per_guide=total,
                useful_macs_per_transit=k*k/v, pump_teeth=len(chart(addresses)), pump_aperture_teeth=2*addresses[-1]+1,
                pump_span_thz=2*addresses[-1]*c['pitch_ghz']/1000., sparse_filter=port,
                input_and_output_db=port_loss, site_floor_mm2=site, rate_gvec_s=rate, useful_tops=tops,
                upper_tops_mm2=tops/site, pump_energy_norm=spectral_ratio, pump_pj=pump,
                amp_pj=amp, core_fj_mac=1000*(pump+amp)/n**2,
                ase_field_floor=math.sqrt((gain-1)*c.get('nsp',1.)/c['bright']))
