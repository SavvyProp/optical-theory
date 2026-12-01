"""Loss budget sensitivity on identical matrix/column seeds. Each pair is fresh."""
import loaded as l
for loss,db in [([.20,.25],25.),([.30,.35],26.),([.40,.45],27.)]:
    l.DB[:]=loss
    for seed,B,prof in [(l.SEED+1,1,'real'),(l.SEED+2,4,'IQ')]:
        row=l.physical(seed,B,db,8,prof)
        row['return_loss_db_native_idler']=loss
        l.save(row)
        print(loss,B,row['two_stage_rms'],[(min(r['loaded_projection_db']),r['partial_fJ_MAC']) for r in row['stages']],flush=True)
