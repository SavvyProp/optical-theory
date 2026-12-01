"""Fixed lower-loss sensitivity at the original filter bandwidth, equal port energies."""
from loaded_test import r,l,loaded
l.DB[:]=[.20,.25]
r.DB=25
for offset,B in [(1,1),(4,4),(11,1),(14,4),(21,1),(24,4)]:
    loaded(B,r.SEED+offset,9)
