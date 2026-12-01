"""Preselected operating points, then independent confirmations."""
import loaded_test as t
for bw,db,bright,loss in [(1.5,25,200000,[.30,.35]),(1.5,25,200000,[.20,.25]),(2.,26,200000,[.46,.56])]:
    t.r.BW=bw
    t.r.DB=db
    t.l.BRIGHT=bright
    t.l.DB[:]=loss
    for B in (1,4):
        t.loaded(B,t.r.SEED+B,9)
