"""Calibrate finite switch apertures using only the existing 127 pump addresses."""
import numpy as np
from wrappers import rotation


def equalize(m):
    c=m.cfg;P=m.P;fs=m.fs;n=m.n;g=m.partial;h=P//g;t=np.arange(fs)/fs
    edge=c.get('edge_ps',1.5)*c.get('spacing_ghz',25)/1000
    phase=np.exp(2j*np.pi*t[:,None]*m.grid); kmax=2*int(m.grid[-1])+1
    grid=np.arange(g); D=np.exp(2j*np.pi*np.outer(grid,grid)/g)/g
    H=(m.imix if g==P else m.partial_mix)@D
    B=np.zeros((fs,n,P*P),complex);B0=B.copy()
    old=np.zeros((fs,P*P),complex)
    for v in range(P):
        for i in range(P):
            a=(i-v)%P;ch=v*P+i;d=m.delays[i];u=t-d
            gate=np.sin(rotation(u+m.delays[-1],edge))*np.cos(rotation(u-1,edge)) if c.get('capture_gate',False) else 1.
            for arm in range(g):
                delta=d+m.clock_shift+arm/g+(a//g)/P
                tt=t-delta
                sp=np.where(tt<0,np.cos(rotation(tt,edge)),np.sin(rotation(tt,edge)))
                # Include the same fixed optical insertion for this visit.
                coef=H[a%g,arm]*np.exp(-2j*np.pi*m.grid*delta)*m.ds**v*m.di**(P-1-v)/np.sqrt(h)
                B0[:,:,ch]+=(phase*coef).conj()
                B[:,:,ch]+=(phase*coef).conj()*(sp*gate)[:,None]
            old[:,ch]=m.pumps[v][i,m.sl]
    # Solve for the minimum change to the existing drive, then retain only
    # physically available lines. The guarded and ideal matrices are built
    # with the same effective phase reference and cold loss.
    goal=np.einsum('tnc,tc->tn',B0,old)
    bh=B.conj().transpose(0,2,1);reg=c.get('guard_regularization',.05)
    normal=bh@B
    norm=np.max(np.sum(abs(normal),axis=-1));u=old.copy()
    def project(v):
        f=np.fft.fft(v,axis=0);f[kmax:]=0;return np.fft.ifft(f,axis=0)
    for _ in range(c.get('guard_iterations',14)):
        e=goal-np.einsum('tnc,tc->tn',B,u)
        direction=np.einsum('tcn,tn->tc',bh,e)-reg*(u-old)
        u=project(u+direction/(norm+reg))
    for v in range(P):
        local=u[:,v*P:(v+1)*P].T
        m.pumps[v]=np.tile(local,(1,m.span))*m.pumpwin
