"""Constant-brightness analytic estimate of ASE carried from a partial-loop SOA to the row OPA."""
from math import log10, sqrt


def partial_ase(route_db, guide_loss_db, spool_credit_db, net_db, interface_db, nsp, row_db, brightness, visits=65):
    net=10**(net_db/10)
    access=10**(-interface_db/20)
    emitted=nsp*(net/access**2-1)*access
    power=net*10**((spool_credit_db-route_db-guide_loss_db)/10)
    before_row=emitted*sum(power**k for k in range(visits))*10**(-(route_db+guide_loss_db)/10)
    return dict(added_before_row=before_row,field_rms_scale=sqrt(before_row*10**(row_db/10)/brightness),
                row_gain_for_10pct_field_noise_db=10*log10(.1**2*brightness/before_row))


if __name__=='__main__':
    for route in (.253,.422):
        for net in (.15,.30):
            p=partial_ase(route,.05,.0054,net,1.,2.5,43.,500_000)
            print(route,net,p)
