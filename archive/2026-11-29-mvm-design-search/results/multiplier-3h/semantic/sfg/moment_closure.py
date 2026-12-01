"""Matrix-aware first-moment pump depletion using the entire bright input covariance."""
import json
from math import sqrt
import numpy as np
from inverse_program import COUPLING
from nonlinear_compiler import test

class MeanPulse:
    def __init__(self,r,loss,factor):
        self.r=r;self.at,self.it,self.pt=10**(-np.array(loss)/20);self.factor=factor
    def __call__(self,d,p,c,slope,which):
        h=COUPLING*sqrt(slope)/12
        def df(d,p,c):return -p.conj()*c,-self.factor*np.einsum('it,it->t',d.conj(),c),d*p
        for turn in range(self.r):
            for j in range(12):
                a,b,v=df(d,p,c)
                e,f,w=df(d+.5*h*a,p+.5*h*b,c+.5*h*v)
                m,n,u=df(d+.5*h*e,p+.5*h*f,c+.5*h*w)
                q,r,z=df(d+h*m,p+h*n,c+h*u)
                d=d+h/6*(a+2*e+2*m+q);p=p+h/6*(b+2*f+2*n+r);c=c+h/6*(v+2*w+2*u+z)
            if turn+1<self.r:d=d*self.at;c=c*self.it;p=p*self.pt
        return d,c
if __name__=='__main__':
    for seed in [101,117,159,211]:
        for d in [1,2]:
            for g,b in [(24,85000),(25,100000),(25,135000)]:
                for phi in [1.,1.7]:
                    r=test(48,2,2,g,b,seed,2,d,.05,1,6,5,base_iters=20,terminal_target=.65,fit_mode='covariance',moment_factor=phi)
                    print(json.dumps(r,allow_nan=False),flush=True)
