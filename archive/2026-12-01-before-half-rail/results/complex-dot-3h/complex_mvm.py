"""Direct amplitude-and-phase encoding and a row-scheduled complex optical MVM.

The packet compiler and the ideal field simulation are independent of the
finite-guide, pump, noise, routing and footprint estimates in this directory.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np


@dataclass(frozen=True)
class Port:
    size: int
    teeth: int = 128
    guards: int = 2
    spacing_ghz: float = 24.
    phase_reference: str = 'flat'

    def __post_init__(self):
        if min(self.teeth, self.size) < 1 or self.size % self.teeth or self.guards < 0:
            raise ValueError("Each rail needs a whole number of complex coordinates.")
        if self.spacing_ghz<=0 or self.phase_reference not in ('flat','chirp'):
            raise ValueError("Choose a positive pitch and a flat or chirped optical phase reference.")

    @property
    def word_ps(self):
        return 1000./self.spacing_ghz

    @property
    def rails(self):
        return self.size // self.teeth

    @property
    def slots(self):
        return self.teeth + 2*self.guards

    @property
    def active(self):
        return np.arange(self.guards, self.guards+self.teeth)

    @property
    def reference(self):
        if self.phase_reference=='flat':return np.ones(self.teeth)
        j=np.arange(self.teeth)
        return np.exp(1j*np.pi*j*(j+self.teeth%2)/self.teeth)

    def row_carrier(self,coordinate,conjugate_output=False):
        native=self.guards+coordinate
        return native if conjugate_output else self.slots-1-native

    def physical_matrix(self,matrix,conjugate_output=False):
        """Use the same fixed optical reference on the input and the output."""
        if self.phase_reference=='flat':return matrix
        reference=np.tile(self.reference,self.rails)
        output_reference=reference.conj() if conjugate_output else reference
        return output_reference[:,None]*matrix*reference.conj()[None,:]

    def encode(self, coordinates):
        x = np.asarray(coordinates, dtype=complex)
        if x.shape[-1] != self.size:
            raise ValueError("Wrong vector length.")
        z = np.zeros((*x.shape[:-1],self.rails,self.slots),complex)
        z[...,self.active] = x.reshape(*x.shape[:-1],self.rails,self.teeth)*self.reference
        return z

    def decode(self, combs):
        z = np.asarray(combs)
        if z.shape[-2:] != (self.rails,self.slots):
            raise ValueError("Expected the native rail and tooth axes.")
        return (z[...,self.active]*self.reference.conj()).reshape(*z.shape[:-2],self.size)


class RowMultiplier:
    def __init__(self, matrix, port, rows_per_step, *, conjugate_output=False):
        self.matrix = np.asarray(matrix,dtype=complex)
        self.port = port
        self.rows = rows_per_step
        if self.matrix.shape != (port.size,port.size):
            raise ValueError("The matrix must match its input and output ports.")
        self.conjugate_output=conjugate_output
        self.optical_matrix=port.physical_matrix(self.matrix,conjugate_output)
        if rows_per_step < 1 or port.teeth % rows_per_step:
            raise ValueError("Parallel rows must divide the occupied teeth per rail.")
        self.fold = port.teeth // rows_per_step
        self.steps = port.size // rows_per_step

    def schedule(self, step):
        if not 0 <= step < self.steps:
            raise IndexError(step)
        rail, offset = divmod(step,self.fold)
        coordinates = np.arange(self.rows)*self.fold+offset
        return rail, rail*self.port.teeth+coordinates, self.port.row_carrier(coordinates,self.conjugate_output)

    def pump_packet(self, step, row_path, input_rail):
        """Return the distinct sum-frequency indices and fields of one weight packet.

        Indices are relative to the sum of the lowest input and intermediate
        carriers. A fixed reference phase defines the sign of the nonlinear coupling.
        """
        _, rows, carriers = self.schedule(step)
        width = self.port.teeth
        columns = slice(input_rail*width,(input_rail+1)*width)
        return self.port.active+carriers[row_path], self.optical_matrix[rows[row_path],columns].conj()

    def propagate(self, input_combs):
        """Emit Ax through the output converter, or conj(Ax) directly on the native teeth."""
        native = np.asarray(input_combs)
        self.port.decode(native)
        intermediate = np.zeros_like(native,dtype=complex)
        x = native[...,self.port.active]
        for step in range(self.steps):
            rail, rows, carriers = self.schedule(step)
            row_sums = np.zeros((*native.shape[:-2],self.rows),complex)
            for input_rail in range(self.port.rails):
                start = input_rail*self.port.teeth
                columns = slice(start,start+self.port.teeth)
                pump = self.optical_matrix[rows,columns].conj()
                row_sums += x[...,input_rail,:].conj() @ pump.T
            intermediate[...,rail,carriers] = row_sums
        if self.conjugate_output:
            return intermediate
        return intermediate[...,::-1].conj()


def complex_normal(rng,shape):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2.)


def tests(size,rows,seed,phase_reference='flat'):
    rng = np.random.default_rng(seed)
    port = Port(size,phase_reference=phase_reference)
    A,B = [complex_normal(rng,(size,size))/np.sqrt(size) for _ in range(2)]
    a,b = [RowMultiplier(w,port,rows) for w in (A,B)]
    x = complex_normal(rng,(4,size))
    y = a.propagate(port.encode(x))
    ab = port.decode(b.propagate(y))
    reference = np.einsum('rj,bj->br',A,x)
    two_stage = np.einsum('rj,bj->br',B,reference)
    err = lambda actual,target: float(np.linalg.norm(actual-target)/np.linalg.norm(target))
    # Every independently addressed matrix entry is exercised in both quadratures.
    basis_error = [0.,0.]
    for start in range(0,size,32):
        jj = np.arange(start,min(start+32,size))
        block = np.zeros((len(jj),size),complex)
        block[np.arange(len(jj)),jj] = 1
        for phase_index,phase in enumerate((1.,1j)):
            actual = port.decode(a.propagate(port.encode(phase*block)))
            basis_error[phase_index] = max(basis_error[phase_index],float(abs(actual-phase*A[:,jj].T).max()))
    addressed = np.concatenate([a.schedule(s)[1] for s in range(a.steps)])
    assert np.array_equal(np.sort(addressed),np.arange(size))
    for s in range(a.steps):
        k,p = a.pump_packet(s,rows-1,port.rails-1)
        assert len(np.unique(k))==port.teeth and p.shape==(port.teeth,)
    # Independently mix every frequency pair for selected rows. The DFG
    # product in time is a convolution and only one difference bin is read.
    physical_error=0.
    for stage,lane in ((0,0),(a.steps//2,rows//2),(a.steps-1,rows-1)):
        _,rr,kk=a.schedule(stage);measured=0j
        for rail in range(port.rails):
            addr,weights=a.pump_packet(stage,lane,rail)
            spec=np.zeros(4*port.slots,complex);spec[addr]=weights
            pump=np.fft.ifft(spec)*len(spec)
            signal=np.fft.ifft(port.encode(x[0])[rail],n=len(spec))*len(spec)
            measured+=(np.fft.fft(pump*signal.conj())/len(spec))[kk[lane]]
        coordinate=measured.conjugate()*port.reference[rr[lane]%port.teeth].conj()
        physical_error=max(physical_error,float(abs(coordinate-reference[0,rr[lane]])))
    result = dict(ideal_frequency_convolution_max_abs_error=physical_error,size=size,rows_per_step=rows,steps=a.steps,rails=port.rails,
                  weight_indices_per_guide_packet=port.teeth,maximum_basis_error=basis_error,
                  dense_relative_error=err(port.decode(y),reference),
                  two_independent_stages_relative_error=err(ab,two_stage),
                  rotation_relative_error=err(a.propagate(1j*port.encode(x)),1j*y),
                  seed=seed,phase_reference=phase_reference)
    assert max(physical_error,*basis_error,result['two_independent_stages_relative_error'])<2e-12
    return result


if __name__=='__main__':
    results=[tests(n,m,10737+n) for n in (512,1024) for m in (32,64,128)]
    results.extend(tests(n,128,10737+n,'chirp') for n in (512,1024))
    Path(__file__).with_name('basis.json').write_text(json.dumps(results,indent=2)+'\n')
    for r in results:
        print(r['size'],r['rows_per_step'],r['two_independent_stages_relative_error'])
