"""Use the campaign's physical finite-edge AWGR interfaces with balanced type-0.

Actual shared high-frequency return, 2 arms per site, depleted propagation and
calibrated physical input/output router transfer. Both profiled and rectangular
source pulses use the same aperture at the next independent stage.
"""
import json,sys,math,argparse
import numpy as np
from loaded import HERE
from type0_loaded import NativePair
sys.path.insert(0,str(HERE.parent/'system'))
from crt import CRT
from packet import run,make_matrix

class PairedCRT(CRT):
    def __init__(self,config):
        c=config.copy();d=c['device_model'].copy()
        # Effective archive slope at 40ps includes both high-pump arms. The
        # native photon units for propagation still use the one-arm coupling.
        lens=d.get('length_mm',21)
        ee=d.get('intrinsic_shg21',18.5)
        c['slope']=ee*(lens/21)**2/80
        c['walk_ps']=0;c['idler_walk_ps']=0
        super().__init__(c)
        self.norm*=np.sqrt(2)
        d.pop('intrinsic_shg21',None)
        pair=NativePair(seed=c['seed'],pitch=c['spacing_ghz'],db=c['gain_db'],bright=c['bright'],ns=c['samples'],
                      **d)
        self.pair=pair
        ft=(self.f-self.grid.mean())*(c['spacing_ghz']/1000)
        fp=(self.f-2*self.grid.mean())*(c['spacing_ghz']/1000)
        if d.get('profile','fit-0')=='flat':tau=0.
        else:tau=3.75034*lens/21+d.get('extra_walk',0)
        self.tau=tau
        low_beta=.004*lens/21; hi_beta=.0063*lens/21
        pair.dfund=.5*(2*np.pi*ft)**2*low_beta
        pair.dpump=2*np.pi*fp*tau+.5*(2*np.pi*fp)**2*hi_beta
        M=pair.M
        pair.df=np.exp(-.5j*pair.dfund/M)*pair.nativeatt**(.5/M)
        pair.dp=np.exp(-.5j*pair.dpump/M)*pair.highatt**(.5/M)
        pair.pre_f=np.exp(.5j*pair.dfund);pair.pre_p=np.exp(.5j*pair.dpump)
    def program(self,w):
        p=self.pair; M=p.M;z=(np.arange(M)+.5)/M-.5
        x=self.grid[:,None];y=self.grid[None,:]
        n=self.span
        m=p.dpump[(x+y)*n]-p.dfund[x*n]-p.dfund[y*n]
        echo_number=np.cumsum([j in p.echoes for j in range(M)])
        form=np.sinc(m/(2*np.pi*M))*np.mean(np.exp(-1j*m[...,None]*z)*p.chi*p.highatt**(z+.5)*p.ec_high**echo_number,axis=-1)
        form*=p.nativeend**self.stations
        super().program(w/form)
    def one_mix(self,s,i,p):
        dev=self.pair
        ab=np.stack((s+i,s-i))/np.sqrt(2)
        hd=np.stack((p,-p*np.exp(1j*dev.pump_err)))
        a,b=dev.arm(ab,hd)
        s[:]=(a[0]*dev.real_r[0]+a[1]*dev.real_r[1])/np.sqrt(2)
        i[:]=(a[0]*dev.real_r[0]-a[1]*dev.real_r[1])/np.sqrt(2)
        p[:]=(b[0]-b[1]*np.exp(-1j*dev.pump_err))/2

def config(pitch,d,seed,streams=2,calls=6):
    return dict(topology='crt',periods=1,cyclic=True,physical_wrap=True,punctured=True,pump_guard=0,
        slope=.032,reads=96,port_db=1.4,lap_db=.15,nsp=1,samples=360,steps=3,calls=calls,streams=streams,
        fine_xt=25,out_xt=25,vacuum=True,calibrate=True,cap_db=30.,edge_ps=1.5,bright=180000,issue_ns=1.,
        gain_db=29.,trim_db=.3,terminal_pad=1,u_ret=.72,pump_lap_db=1.08,seed=seed,spacing_ghz=pitch,
        device_model=d)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('kind',choices=('physical','second'));opt=ap.parse_args()
    with (HERE/('type0-port-'+opt.kind+'.jsonl')).open('w') as dst:
        for seed in (462,8009):
            for pitch in (25.,50.):
                for name in ('slope-only','same-device','improved','chen'):
                    if name=='chen':
                        ll=7;d=dict(profile='qpm12',length_mm=ll,extra_walk=(.164-3.75034/21)*ll,
                            intrinsic_shg21=20.44*2.1**2,native_db_cm=.76,high_db_cm=.69,mult=4)
                    else:
                        d=dict(profile='fit-0',length_mm=21,mult=3,native_db_cm=.25 if name=='same-device' else 0 if name=='slope-only' else .05,
                            high_db_cm=.9 if name=='same-device' else 0 if name=='slope-only' else .15)
                    d['phase_error']=.002
                    c=config(pitch,d,seed)
                    if opt.kind=='physical':
                        v=run(c,PairedCRT)
                    else:
                        # Carry every emitted sample from a first independent
                        # restored optical stage into a second physical stage.
                        a=PairedCRT(c);b=PairedCRT(c);rng=np.random.default_rng(seed)
                        U=make_matrix(rng,64,'dense');V=make_matrix(rng,64,'dense')
                        ss=[a,b];ww=[U,V];stores=[None,None];states=[];cash=[[],[]]
                        for stage,W in zip(ss,ww):
                            stage.program(W);tr=stage.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(3,64)))
                            _,stage.mean,_=stage.flow(tr,rng,training=True,dynamic=False)
                            states.append(np.full(2,np.log(stage.gain)+.3*np.log(10)/10))
                        dx=0;dy=0;gains=[];first=0;tarfirst=0
                        for j in range(6):
                            x=rng.uniform(-np.sqrt(3),np.sqrt(3),(2,64))
                            input=a.encode(x)
                            for k,(stage,W) in enumerate(zip(ss,ww)):
                                pre,stores[k],cost=stage.flow(input,rng,return_data=stores[k])
                                input,states[k],amp,ase=stage.amplify(pre,states[k],rng,True)
                                cash[k].append([cost['pump_pj'],amp+ase])
                                x=x@W.T
                                want=stage.encode(x)
                                err,den,g=stage.scores(input,want)
                                if k==0:first+=err;tarfirst+=den
                            dx+=err;dy+=den;gains.append(g)
                        cost=[]
                        for k in range(2):
                            r=np.asarray(cash[k]);cost.append(((r[0,0]+95*np.mean(r[1:,0]))/96+np.mean(r[:,1]))*1000/4096)
                        v={'single_rms':np.sqrt(first/tarfirst),'pair_rms':np.sqrt(dx/dy),'cost_per_stage_fj_mac':cost,
                           'terminal_min_proj_db':min(gains),'calls':6,'streams':2}
                    dst.write(json.dumps(dict(source_case=name,config=c,result=v))+'\n');dst.flush()
