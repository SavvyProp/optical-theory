"""Ideal four-port truth table and finite-isolation bound for the proposed error injection."""
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def switch(mode, converter_exit, error_in, eps=0.):
    """Fixed port references. Output order is (native return, row bus)."""
    h = math.sqrt(1.-eps**2)
    if mode=="recirculate":
        return h*converter_exit+1j*eps*error_in, 1j*eps*converter_exit+h*error_in
    if mode=="release_or_write":
        return eps*converter_exit+1j*h*error_in, 1j*h*converter_exit+eps*error_in
    raise ValueError(mode)


def audit():
    from native_route import ROUTES, return_loss_budget
    from rf_schedule import separate_return_drive
    record=json.loads((HERE/"qualification/current.json").read_text())
    d=separate_return_drive(record["rf_driver"],4.5,2)
    states=[]
    max_norm_error=0.
    # All four basis port transfers and superposition are exercised in each state.
    for mode in ("recirculate","release_or_write"):
        for eps in (0.,.1):
            for a,b in ((1,0),(0,1),(1,1j),(2-3j,.25+.5j)):
                u,v=switch(mode,a,b,eps)
                max_norm_error=max(max_norm_error,abs(abs(u)**2+abs(v)**2-abs(a)**2-abs(b)**2))
        if mode=="recirculate":
            assert switch(mode,1.,0.)==(1.,0j) and switch(mode,0.,1.)==(0j,1.)
        else:
            assert switch(mode,1.,0.)==(0j,1j) and switch(mode,0.,1.)==(1j,0j)
    assert max_norm_error < 1e-13
    # Use arbitrary, time-varying complex g and arbitrary converter residuals
    # in all 66 written packets in both independently clocked RF slots.
    # Fixed phase i in the cross-state port is part of the error calibration.
    max_err=0.
    for lane in (0,1):
        for m in range(66):
            error=(1+.2*math.cos(m+.1*lane))*cmath.exp(1j*(.17*m+.61*lane))
            residual=(m/11-.7j)*cmath.exp(-1j*.23*m)
            stored,dumped=switch("release_or_write",residual,-1j*error)
            max_err=max(max_err,abs(stored-error),abs(dumped-1j*residual))
    assert max_err<1e-13
    for name,opts in ROUTES.items():
        budget=return_loss_budget(4.5,.75,**dict(opts,frame_selector_mm=0.,frame_selector_total_db=0.))
        a=10**(-budget["replacement_native_route_db"]["partial"]/20.)
        # RF pulse measurement combines worst bar/cross leakage; treating this
        # entire power budget as cross-state retained field is conservative for
        # that RF model. A DC write bias has yet to be characterized.
        eps=10**(-d["partial_release_isolation_db"]/20)
        ratio=eps*a
        states.append(dict(route=name,eps=eps,amplitude_feedback=ratio,
                           geometric_tail_bound_relative_to_new_bounded_error=ratio*(1-ratio**65)/(1-ratio)))
    return dict(max_energy_balance_error=max_norm_error,max_ideal_port_assignment_error=max_err,
                two_interleaved_slots=2,write_indices_per_slot=66, illustrative_write_leakage_bound=states,
                scope="Passive port identity and timing-slot indexing only. The leak bound assumes normalized bounded error and linear passive residual transport; nonlinear conversion/depletion, shaped g bandwidth, timing, RF bias, and actual written masks are not evaluated.")


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
