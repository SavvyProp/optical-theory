"""Coherently demultiplex a single vector into low-brightness repeated reads."""
import json
from coherent_core_visits import test
if __name__=='__main__':
    for n,k,l in [(48,2,2),(48,2,3),(64,2,3),(64,3,2)]:
        for r in [1,2,3]:
            for d in [1,2,4,8]:
                for db,p in [(24,60000),(25,100000)]:
                    q=test(n,k,l,db,p,261126,r,[.05,.05,.05],copies=d,copy_path_db=.4*(d>1),copy_pump_return_db=.25)
                    print(json.dumps(q,allow_nan=False),flush=True)
