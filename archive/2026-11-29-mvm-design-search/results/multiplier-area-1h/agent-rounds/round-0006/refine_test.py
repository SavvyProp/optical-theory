"""Held-out checks using fixed pilot/RNG, energy and training length."""
from loaded_test import r,loaded
from train import refine
if __name__=='__main__':
    for offset,B in [(1,1),(4,4),(11,1),(14,4),(21,1),(24,4)]:
        loaded(B,r.SEED+offset,9,refine)
