"""Causal finite-tap routing on a single rectangular comb period."""
import math
import numpy as np


def rotation(t, edge):
    if edge <= 0: return (t>=0)*np.pi/2
    gamma=np.arctanh(1-4*np.arcsin(np.sqrt(.1))/np.pi)
    return np.pi/4*(1+np.tanh(2*gamma*t/edge))


def circular_arm_weights(t,d,edge):
    # The switch at input sends a suffix via the short arm and the prefix
    # via the additional T delay; a driven switch aligns the two output paths.
    # All rejected paths are time displaced and require a cleared slot.
    if d==0:return np.ones_like(t)
    amp_in=np.sin(rotation(np.minimum(t,1-t),edge))
    amp_out=np.sin(rotation(abs(t-d),edge))
    return amp_in*amp_out


class WrappedRouter:
    def __init__(self,modulus,samples,period_ps,edge_ps,implementation,channel_step=1,offset=0.,branch_delay=False):
        if samples%(modulus*channel_step):raise ValueError('The temporal sampling grid must resolve every router tap delay')
        self.m=modulus;self.ns=samples;self.t=np.arange(samples)/samples
        self.edge=edge_ps/period_ps;self.kind=implementation;self.step=channel_step
        self.weights=np.exp(2j*np.pi*np.outer(np.arange(modulus),np.arange(modulus))/modulus)/modulus
        if branch_delay:self.weights=np.eye(modulus,dtype=complex)/np.sqrt(modulus)
        self.weights*=np.exp(2j*np.pi*np.arange(modulus)*offset/(modulus*channel_step))[None,:]
        self.init_amp={'active':1/np.sqrt(2),'passive':.5,'circular arms':1.,'short FIR':1.,'adaptive fold':1.}[implementation]
        idx=np.arange(samples)
        self.fields=[];self.select=[]
        for k in range(modulus):
            shift=k*samples//(modulus*channel_step);orig=(idx-shift)%samples
            self.select.append(orig)
            if implementation=='circular arms':
                self.fields.append(circular_arm_weights(self.t,shift/samples,self.edge))
            elif implementation=='passive':
                self.fields.append(np.ones(samples)*.5)
            else:
                # Input two-window merger, at t=T. For the same input harmonic
                # demanded at v, the filter arm samples t=T+v-d.
                u=self.t-shift/samples;theta=rotation(u,self.edge)
                self.fields.append(np.where(u>=0,np.sin(theta),np.cos(theta))/np.sqrt(2))
        self.fields=np.asarray(self.fields)

    def input(self,x,mix):
        paths=np.stack([x[:,o]*a for o,a in zip(self.select,self.fields)],axis=1)
        return np.einsum('am,bmt->bat',mix@self.weights,paths,optimize=True)

    def output(self,x,mix):
        base=np.einsum('am,bat->bmt',mix,x,optimize=True)
        # base indexes the ideal spatial port. Apply the common FIR coefficient
        # at each physical arm and coherently align its early/late output slots.
        arms=np.einsum('am,bat->bmt',self.weights,base,optimize=True)
        out=np.zeros((len(x),self.ns),complex)
        for k,o in enumerate(self.select):
            if self.kind in ('active','adaptive fold'):
                # Early means y(v), late means y(v+T); both go through one
                # time-selecting switch before a single passive 50:50 combiner.
                d=k/(self.m*self.step)
                early=np.cos(rotation(self.t-1,self.edge));late=np.sin(rotation(self.t,self.edge))
                if self.kind=='adaptive fold':
                    # Return unused coupling to the through path after the
                    # last possible tail. This common driven output coupler
                    # operates on the two stored time windows, after routing.
                    threshold=(self.m-1)/(self.m*self.step)
                    theta=np.pi/4-.5*rotation(self.t-threshold,self.edge)
                    a=np.where(self.t>=d,early*np.cos(theta),late*np.sin(theta))
                else:a=np.where(self.t>=d,early,late)/np.sqrt(2)
            elif self.kind=='short FIR':
                # Collect one T window centered on the native waveform. Raw
                # impulse response lasts (R-1)T/(R*step) beyond the packet.
                delay=k*self.ns//(self.m*self.step);mid=(self.m-1)*self.ns//(2*self.m*self.step)
                offset=np.arange(self.ns)+mid-delay
                keep=(offset>=0)&(offset<self.ns)
                out[:,keep]+=arms[:,k,offset[keep]]
                continue
            else:a=self.fields[k]
            out+=arms[:,k,o]*a
        return out
