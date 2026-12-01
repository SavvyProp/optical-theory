"""Public static weight compiler and physical output transfer for the full array."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from physics import compiler,front_transform,RingBank,PORT,D,F,RAILS

class SpaceTime:
    def __init__(self,amp,delay_bins=(1,2,4),coupler_db=.10,loss_db_cm=.76,*,both=False):
        self.amp=amp
        self.bank=RingBank(rail_delay_bins=tuple(delay_bins),spatial_transform_db=3*coupler_db,
                           guide_loss_db_cm=loss_db_cm,native_only=True,input_decoder=both)
        P,(self.H,self.transfer),self.metadata=compiler(self.bank,amp.fs,amp.settings.terminal_pad)
        term=amp.cell.out_filter[3*np.arange(F)]
        # The existing full-array compiler already applies 1/term on each of
        # the output teeth. Keep that operation exactly once.
        ref=PORT/term[:,None]
        self.C=np.stack([np.linalg.solve((ref.conj().T@ref).real,(ref.conj().T@p).real) for p in P])
        self.relative_program_residual=float(np.linalg.norm(np.einsum('fd,mdb->mfb',ref,self.C)-P)/np.linalg.norm(P))
        if self.relative_program_residual>1.e-7:
            raise ValueError('Native real programmable matrix support is required.')
        if both:self.front_H,self.front_transfer,self.front_correction=front_transform(self.bank,amp.fs,amp.settings.terminal_pad)

    def program(self,rows):
        """Pass all eight (128,N) real output-row matrices together, before DFG."""
        w=np.asarray(rows).reshape(RAILS,D,-1)
        if self.bank.input_decoder:
            if w.shape[-1]!=RAILS*D:raise ValueError('Input-side compiler requires all eight input rails.')
            f=self.front_H
            z=np.einsum('oid,mi->omd',w.reshape(-1,RAILS,D),f)
            z=np.einsum('omd,mdk->omk',z,self.front_correction)
            w=np.einsum('omk,mj->ojk',z,f).reshape(RAILS,D,-1)
        u=np.einsum('mj,jdn->mdn',self.H,w)
        u=np.einsum('mde,men->mdn',self.C,u)
        return np.einsum('jm,mdn->jdn',self.H.T,u)

    def decode(self,fields,*,vacuum):
        """After the PSA, spent loss ports take independent vacuum once."""
        f=np.asarray(fields)
        out=self.amp.cell.advance(self.H@f,self.transfer)
        if vacuum:
            out+=self.amp.cell.advance(self.amp.vacuum(f.shape),np.sqrt(np.maximum(0.,1-abs(self.transfer)**2)))
        return self.H.T@out

    def encode(self,fields,*,vacuum=True):
        """When both=True, insert this passive unitary at each input before the front PSA."""
        if not self.bank.input_decoder:raise ValueError('Select both=True to assemble the front network.')
        f=np.asarray(fields);h=self.front_transfer
        result=self.amp.cell.advance(self.front_H@f,h)
        if vacuum:result+=self.amp.cell.advance(self.amp.vacuum(f.shape),np.sqrt(np.maximum(0.,1-abs(h)**2)))
        return self.front_H.T@result
