"""Modular sorter/duplicator continuum, with a broadband cooperative output star."""

import numpy as np

from footprint import write


def transfer(n, sites, modulo, seed):
    groups=n//sites
    assert n%sites==0 and groups%modulo==0
    copies=groups//modulo
    freqs=np.arange(n)
    # Definition of programmed supermodes at each q. Dividing replication
    # amplitudes and a normalized spatial star retain passive normalization.
    F=np.array([np.where(freqs%modulo==r,np.exp(-2j*np.pi*freqs*l/groups)/np.sqrt(copies),0)
                for r in range(modulo) for l in range(copies)])
    rng=np.random.default_rng(seed)
    w=rng.normal(size=(n,n))/np.sqrt(n)
    worst=inside=outside=power=0.
    for d in range(2*n-1):
        out=d-freqs; valid=(out>=0)&(out<n)
        target=np.zeros(n,complex); target[valid]=w[out[valid],freqs[valid]]
        H=np.exp(-2j*np.pi*np.outer(np.arange(sites),out)/n)/np.sqrt(sites)
        matrix=(H.T[:,:,None]*F.T[:,None,:].conj()).reshape(n,n)
        co=matrix.conj().T@target
        y=matrix@co
        inside+=np.linalg.norm((y-target)[valid])**2;outside+=np.linalg.norm(y[~valid])**2
        power+=np.linalg.norm(co)**2
        # Checking all q targets above exercises a dense arbitrary W on all n²
        # basis entries. Unitarity is identical up to a diagonal on columns as
        # q changes; two explicit unitary checks suffice.
        if d in (0,n+3):worst=max(worst,np.linalg.norm(matrix.conj().T@matrix-np.eye(n),2))
    norm=np.linalg.norm(w)**2
    assert max(np.sqrt(inside/norm),np.sqrt(outside/norm),abs(power/norm-1),worst)<1e-11
    return dict(n=n,sites=sites,input_groups=groups,input_sorter_ports=modulo,
                signal_frequencies_per_register=n//modulo,coherent_copies_per_group=copies,
                pump_lines=2*n-1,unitary_check=worst,all_basis_entry_rms=np.sqrt(inside/norm),
                exterior_basis_rms=np.sqrt(outside/norm),relative_pump_power=power/norm)


def physical(n,sites,g,grid):
    p=n//sites;h=p//g;T=1000/grid
    return dict(n=n,sites=sites,full_input_rail_groups=p,modulo=g,copies=h,
              comb_spacing_ghz=grid,native_span_thz=(n-1)*grid/1000,
              global_pump_span_thz=2*(n-1)*grid/1000,pump_lines=2*n-1,
              within_global_6p5_thz=2*(n-1)*grid<=6500,
              within_516_address_cap=2*n-1<=516,sorter_response_ps=T*(1-1/g),
              duplicate_delay_ps=T*(h-1)/p,last_site_skew_ps=T*(sites-1)/n,
              total_extra_guard_ps=T*(n-1)/n,two_copy_margin_each_ps=T/(2*n))


if __name__=='__main__':
    checks=[]; physical_cases=[]
    for n,sites in ((32,4),(64,8),(128,8),(128,16),(256,16)):
        p=n//sites
        for g in (1,2,4,8,16):
            if p%g:continue
            checks.append(transfer(n,sites,g,43687))
            for delta in (12.5,25,50,100):
                physical_cases.append(physical(n,sites,g,delta))
    write('hybrid-basis.csv',checks)
    write('hybrid-spectral-size.csv',physical_cases)
