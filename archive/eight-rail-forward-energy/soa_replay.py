"""Full type-II forward MVM with packet-loaded local gain and independently sampled ASE.

Run from optical-theory repository root with numpy/scipy. The native banks expect energy per Fourier
mode in photon-number units and 3 word periods sampled at FS samples/period. Switch and fiber
settings follow the archived selected operating point. Transfer/noise are inserted in the
explicit native return recurrence, after guide conversion and routing on 65 inter-visit trips. The final drop/release bypasses the amplifier sites.
"""
import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

parser=argparse.ArgumentParser()
for name, default, datatype in [('sg',0.3,float),('ig',0.3,float),('outgain',43.,float),('bright',150000.,float),('calls',2,int),('seed',975209,int),('insertion',0.25,float),('esp',5.,float),('nsp',2.,float),('bias',50.,float),('mask',-.1,float),('trim',0.,float),('challenge','dense',str),('eta',5.6,float),('length',.75,float),('reads',96,int),('excess',-.045,float),('rf',9.,float),('grp',1,int),('opalen',6.5,float),('cap',45.,float)]:
    parser.add_argument('--'+name,type=datatype,default=default)
parser.add_argument('--wigner',action='store_true')
parser.add_argument('--out',type=Path,required=True)
a=parser.parse_args()
base=Path('archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split').resolve()
sys.path.insert(0,str(base/'training-evaluation'))
import type_ii_read as tr
import banked_star as bank
from packet import HPJ

def getflow():
    import textwrap
    source=textwrap.dedent(inspect.getsource(bank.NativeBanks.flow))
    original='s*=self.ds;i*=self.di'
    assert source.count(original)==1
    source=source.replace(original,'s=self.active_return(s,0,self.ds,training,final=False); i=self.active_return(i,1,self.di,training,final=False)')
    original='if c[\'source_vacuum\']:s+=np.sqrt(1-self.ds**2)*vac()'
    assert source.count(original)==1
    source=source.replace(original,"if c['source_vacuum']:s+=self.input_loss_noise*vac()")
    original='s=self.next_signal_slot(s)*self.last_ds;i*=self.last_di'
    assert source.count(original)==1
    source=source.replace(original,'s=self.active_return(self.next_signal_slot(s),0,self.last_ds,training,final=True); i=self.active_return(i,1,self.last_di,training,final=True)')
    if a.wigner:
        old="if c['source_vacuum'] and not training:s+=vac()"
        assert source.count(old)==1
        source=source.replace(old,"if c['source_vacuum'] and not training:s+=vac()/np.sqrt(2);i+=vac()/np.sqrt(2)")
        source=source.replace("if c['source_vacuum']:s+=self.input_loss_noise*vac()","pass  # passive reservoirs are applied once inside active_return")
    namespace={}
    exec(compile(source,'archived banked_star.NativeBanks.flow + separate amplifier paths','exec'),vars(bank),namespace)
    return namespace['flow']

class NativeSOACoupon(tr.MaterialBanks):
    def __init__(self,config, W, device):
        gross_db=np.array([a.sg+a.insertion if a.sg else 0.,a.ig+a.insertion if a.ig else 0.])
        self.optical_insert=np.array([a.insertion if a.sg else 0.,a.insertion if a.ig else 0.])
        self.g0=10**(gross_db/10)
        self.esat=a.esp # pJ at amp input, effective at the operating pulse spacing
        self.net=10**(np.array([a.sg,a.ig])/20)
        self.ase_rng=np.random.default_rng(device+0x51A1)
        self.input_loss_noise=np.sqrt(max(0.,1-10**(-config['lap_db']/10)))
        self.diagnostics={'max_pulse_pj':[0.,0.],'sum_pulse_pj':[0.,0.],'pulse_count':[0,0],'min_loaded_rel_db':[0.,0.]}
        c=config.copy()
        c['lap_db']-=a.sg
        c['idler_db']-=a.ig
        coupon=tr.Coupon(length_mm=a.length,segments=1,native_db_cm=.5,high_db_cm=1.,eta=a.eta)
        super().__init__(c,W,device,coupon=coupon)
        assert abs(self.slope-tr.strength(coupon,c['pitch']))<1e-12

    def active_return(self,field,arm,compiled_amp,training,final):
        guide_power=10**(-.5*a.length/10/10)
        def add_noise(photons):
            sig=self.norm*np.sqrt(self.FS/(2*self.bright))*np.sqrt(np.maximum(photons,0.))
            field[:]+=sig*(self.ase_rng.standard_normal(field.shape)+1j*self.ase_rng.standard_normal(field.shape))
        if final or self.g0[arm]==1.:
            field*=compiled_amp
            if a.wigner and not training: add_noise(.5*(1-compiled_amp**2*guide_power))
            return field
        # Equal input and output coupling losses. Local passive loop before amplifier;
        # compute the pulse power at its active section in input-referred pJ.
        eta_out=10**(-self.optical_insert[arm]/20)
        passive=compiled_amp/self.net[arm]
        energy=np.sum(field.real**2+field.imag**2,axis=-1,keepdims=True)*(passive**2*eta_out*HPJ*self.bright/(self.FS*self.norm**2))
        gain=1+(self.g0[arm]-1)/(1+energy/self.esat)
        rel=gain/self.g0[arm]
        if not training:
            d=self.diagnostics
            d['max_pulse_pj'][arm]=max(d['max_pulse_pj'][arm],float(energy.max()))
            d['sum_pulse_pj'][arm]+=float(energy.sum()); d['pulse_count'][arm]+=energy.size
            d['min_loaded_rel_db'][arm]=min(d['min_loaded_rel_db'][arm],float(10*np.log10(rel.min())))
        field*=compiled_amp*np.sqrt(rel)
        if not training and (a.nsp or a.wigner):
            photons=a.nsp*(gain-1)*eta_out
            if a.wigner: photons+=.5*(1-guide_power*compiled_amp**2*rel)
            add_noise(photons)
        return field

class Full(tr.wave.RestoredBank, NativeSOACoupon):
    flow=getflow()
    def __init__(self,*arg,**kw):
        super().__init__(*arg,**kw)
        assert self.__class__.one_mix is tr.MaterialBanks.one_mix
        diags.append(self.diagnostics)
        tiles.append({'peak':float(np.max(np.abs(self.pumps))),'launch_pj':float(self.total_launch_optical_pj),'slope':float(self.slope),'ns':int(self.ns),'FS':int(self.FS)})
tstart=time.monotonic()
opts=json.loads((base/'rf9-selected-heldout-L2.json').read_text())['options']
opts.update(calls=a.calls,gain=a.outgain,bright=a.bright,seed=a.seed,mask_db=a.mask,trim=a.trim,challenge=a.challenge,reads=a.reads,excess=a.excess,rf_mm=a.rf,rf_group=a.grp,opa_length=a.opalen,cap=a.cap)
diags=[];tiles=[]
doc=dict(params={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},tiles=tiles,diagnostics=diags)
try:
    with patch.object(tr.wave,'RestoredBank',Full):
        result=tr.wave.run(SimpleNamespace(**opts))
    count=128*(int(a.sg!=0)+int(a.ig!=0));bias_fj=a.bias*1e-3*count*result['issue_ns']*1e6/1024**2
    doc.update(rate_TOPS=result['timing_tops'],issue_ns=result['issue_ns'],active=count,bias_fj=bias_fj,stages=result['stages'])
    for stage in doc['stages']:
        stage['total_fj_including_bias']=stage['fj_mac']+bias_fj
except (ValueError,ArithmeticError) as e:
    doc['rejected']=str(e)
doc['elapsed']=time.monotonic()-tstart
a.out.write_text(json.dumps(doc,indent=2)+'\n')
print(a.out,doc.get('rejected'),[[round(s['whole_record_rms'],4),round(s['total_fj_including_bias'],2),round(s['min_local_gain_db'],2)] for s in doc.get('stages',[])],flush=True)
