"""Collision-checked collective frequency compaction and whole-device bandwidth.
A single fixed shifter per lane-index bit suffices after group-dependent masks.
"""
from math import ceil,log2
import numpy as np
from bs_blocks import matrices
from bs_modes import relative,record

PITCH=.025


def geometry(k,m,b,J,guard):
    G=ceil(m/b);J=min(J,G);d=max(k,min(m,J*b))
    active_pumps=set();pall=set();iall=set();modes={};cluster_groups={};raw_per=set()
    for g in range(G):
        cluster=g//J;u=g%J;offset=u*b;cluster_groups.setdefault(cluster,[]).append(g)
        nr=min(b,m-g*b)
        raw={offset+r*d-j for r in range(nr) for j in range(k)}
        lo=offset-(k-1)-guard//2;hi=offset+(b-1)*d+guard-guard//2
        permitted=set(range(lo,hi+1));idl=set(range(lo,hi+k))
        active_pumps|=raw;pall|=permitted;iall|=idl
        raw_per.add(max(idl)-min(idl));modes[g]=[offset+r*d for r in range(nr)]
    static_affine=True;numcells=ceil(log2(b));tables=[]
    for cluster,gs in cluster_groups.items():
        table={(g,r):modes[g][r] for g in gs for r in range(len(modes[g]))}
        for bit in range(numcells):
            high={val for (g,r),val in table.items() if (r>>bit)&1}
            low={val for (g,r),val in table.items() if not ((r>>bit)&1)}
            if high&low:static_affine=False
            table={key:(addr-(d-1)*(2**bit) if (key[1]>>bit)&1 else addr) for key,addr in table.items()}
            if len(set(table.values()))!=len(table):static_affine=False
        final={key:addr+cluster*J*b for key,addr in table.items()}
        assert all(address==g*b+r for (g,r),address in final.items())
        tables.extend(final.values())
    assert static_affine and sorted(tables)==list(range(m))
    return dict(groups=G,local_steered_groups=J,cluster_offsets=len(cluster_groups),d=d,bits=numcells,modes=modes,
        active_pump_union=len(active_pumps),occupied_pump_union_with_guards=len(pall),global_pump_span_thz=(max(pall)-min(pall))*PITCH,
        per_slot_full_raw_span_thz=max(raw_per)*PITCH,global_full_raw_span_thz=(max(iall)-min(iall))*PITCH,
        peak_active_program_teeth=b*k,peak_physical_source_width=(b-1)*d+k+guard,
        max_individual_compact_shift_ghz=(d-1)*2**(numcells-1)*25 if numcells else 0,
        max_cluster_shift_ghz=(len(cluster_groups)-1)*J*b*25,
        unique_global_result_addresses=len(tables),passes_static_collision_checks=static_affine)


def transfer(w,b,J,z,leak):
    # Per-guide raw first-order transfer is p[index−j]. An optical band
    # selector passes its own B native-coarse idlers; leakage from other
    # guide outputs can hit exactly another group's valid input to compactor.
    m,k=w.shape;G=z['groups'];J=z['local_steered_groups'];D=z['d']
    h=np.zeros((m,k),complex);rng=np.random.default_rng(83)
    for cluster in range(z['cluster_offsets']):
        gs=list(range(cluster*J,min((cluster+1)*J,G)))
        group_phases={g:np.exp(1j*rng.uniform(0,2*np.pi)) for g in gs}
        for g in gs:
            nr=min(b,m-g*b);offset=(g%J)*b
            for r in range(nr):
                idx=offset+r*D
                for src in gs:
                    src_offset=(src%J)*b;sr=min(b,m-src*b);mult=1. if src==g else leak*group_phases[src]/group_phases[g]
                    for j in range(k):
                        addr=idx-j-src_offset
                        # r_s*D−j_s = source weight address. Values cannot
                        # alias for this single guide because D≥k.
                        rr=(addr+k-1)//D;jj=rr*D-addr
                        if 0<=rr<sr and 0<=jj<k:h[g*b+r,j]+=mult*w[src*b+rr,jj]
    return h


def test(n,m,k,b,J,guard):
    z=geometry(k,m,b,J,guard);rng=np.random.default_rng(63+n+m)
    w=rng.normal(size=(m,k));w/=np.linalg.norm(w,axis=1,keepdims=True)
    # k may exceed native n. A is an explicitly known native isometry; exact
    # filtering restores the same dense public matrix W=Acompile*A.
    A=np.linalg.qr(rng.normal(size=(k,n))+1j*rng.normal(size=(k,n)))[0]
    W=w@A;x=rng.normal(size=(17,n))+1j*rng.normal(size=(17,n))
    codes=[]
    for db in (0.,20.,30.,40.,60.,np.inf):
        leak=0. if np.isinf(db) else 10**(-db/20)
        q=transfer(w,b,J,z,leak)@A
        codes.append(dict(rejection_db='ideal' if np.isinf(db) else db,basis=relative(q,W),independent=relative(x@q.T,x@W.T)))
    assert codes[-1]['basis']<1.e-10
    d=z.copy();d.pop('modes')
    centers=max(1,z['cluster_offsets']);r=.99*10**(-1.1/10)
    use=z['bits']+int(centers>1);fresh_fixed=use*1000/(.25*m*n);warm=fresh_fixed*(1-r)
    return dict(native_input=n,native_outputs=m,internal_input=k,b=b,guard=guard,geometry=d,field=codes,
        fits_global_6p5=z['global_full_raw_span_thz']<=6.5+1e-9,fits_per_slot_6p5=z['per_slot_full_raw_span_thz']<=6.5+1e-9,
        parallel_group_cleanup_filter_banks=z['groups'],desired_passbands_per_bank=b,
        serial_group_cleanup_banks=1,serial_group_filter_offsets=z['local_steered_groups'],
        shared_compactor_translators=z['bits'],additional_cluster_translator=int(centers>1),
        common_reference_unmodified_across_W=True,
        nominal_postshift_warm_fj_mac_per_1pj_pi2_per_full_vector=warm,
        nominal_no_reuse_postshift_fj_mac_per_1pj_pi2_per_full_vector=fresh_fixed,
        conditional_broadcast_or_alignment='If groups are serial rather than simultaneous, store/delay each earlier group to emit one complete native vector.')


def r29():
    rows=[test(n,m,k,b,J,16) for n,m,k,b in ((32,32,32,3),(32,64,40,3),(64,32,80,2),(64,64,64,2),(64,64,80,2),(64,96,80,3))
        for J in sorted(set((1,2,4,8,ceil(m/b))))]
    record(29,parent=27,name='Binary native idler compactor and partial-group pump steering with global span and optical cleanup tests',
      hypothesis='Per-output translating optics can be shared. The guide bank uses coarse idlers while a bit-addressed fixed shifter chain returns all distinct lanes to the native comb. Steer part of the local output-group address through the supplied pump spectrum and the rest through one optional post-cluster translator.',
      construction='Partition G=ceil(M/B) groups into clusters of J. Within a cluster g, pump at gB+rD−j (local g) and target gB+rD. Choose D=max(internal input width, cluster native width). At bit l route lanes with that bit set through a common −(D−1)2^l shift; all remaining rows bypass. This yields gB+r. A fixed/per-cluster shift then adds the cluster base. The main mixer reference stays monochromatic across every unrelated W, and two separately fixed conditional shifters can compress B≤4 lanes. The gain and zero-error addressing proof count partial final groups and tall/wide N/M.',
      falsifier='Enumerate every active/guarded pump and full first-mix idler over all slots/branches, including union across group offsets. Verify select/bypass branches and correct distinct final native coordinates at every intermediate bit. When branches are concurrent, ordinary cross products from one guide can lie exactly on another guide’s necessary address; compare ideal and finite per-guide suppression before WDM fan-in through every native basis vector and 17 independent complex columns.',
      constraints='25 GHz pitch, 6.5 THz usable window. Pure address benchmark in the weak-field limit; nonlinear loaded W efficiency and phase remain in 026–028. Fixed post-compactor estimate assumes all groups of a vector are available together to a fully loaded translator; if instead each of G slots is processed separately, the per-vector control budget must multiply by actual visits, or supply an aligned optical register. One periodic B-passband filter per group is an optimistic component count. Its loss and rejection need measurement. A post-cluster frequency translator needs one address program per cluster bank over the schedule.',tested=rows)
if __name__=='__main__':r29()
