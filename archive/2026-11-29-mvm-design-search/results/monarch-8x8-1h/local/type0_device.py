"""Reprice the physical 21mm device and its speculative shortened/repatterened relatives."""
import argparse,json
from type0_sweep import HERE,evaluate_fast
from type0_loaded import evaluate
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=('grid','validate'));args=a.parse_args()
    with (HERE/('type0-device-'+args.mode+'.jsonl')).open('w') as dst:
        if args.mode=='grid':
            for ll in (21.,13.,8.,5.,3.5):
                for pitch in (25.,40.,50.):
                    for pr in ('fit-0','qpm12'):
                        for u in (.7,.8):
                            c=dict(pitch=pitch,profile=pr,length_mm=ll,native_db_cm=.25,high_db_cm=.9,hops=.15,
                               port_db=1.4,db=29.,bright=180000,ns=256,mult=3,
                               retained=u,phase_error=.003)
                            r=evaluate_fast(c,calls=3)
                            dst.write(json.dumps(r)+'\n');dst.flush()
        else:
            for ll,p,pr in ((21.,25.,'fit-0'),(21.,50.,'fit-0'),(13.,50.,'fit-0'),(8.,50.,'fit-0'),(13.,40.,'qpm12')):
                for h in (.15,.45):
                    c=dict(pitch=p,profile=pr,length_mm=ll,native_db_cm=.25,high_db_cm=.9,hops=h,port_db=1.4,
                       db=29.,bright=180000,ns=384,mult=4,retained=.72,phase_error=.003)
                    r=evaluate(c)
                    dst.write(json.dumps(r)+'\n');dst.flush()
