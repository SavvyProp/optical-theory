# Spatial DFG multiplier with an eight-way optical combiner

Eight guides share a 64 × 64 signed-real matrix. The input and output are both a single optical waveguide carrying the same 64 frequencies at 25 GHz spacing, the same 40 ps packet, and the same signed field convention. One new vector occupies eight guide visits per spatial site. Field-error figures compare the complete waveform within the accepted clock window. The test records light outside that window separately. A mode router returns the idler to the native polarization, and the final SOA restores the optical operating level. The model accounts for polarizer feedthrough and passive insertion. The output can feed the input of a second instance directly. [One-hour search and measured-in-simulation performance](../../results/monarch-8x8-1h/README.md)

![Eight-guide signal rotation and local idler accumulation](optical-layout.svg)

## Programming the matrix

Number the native teeth from 0 to 63. An eight-port cyclic wavelength router sends tooth number \(n=p+8j\) to rail \(p\). On successive visits, that rail traverses all eight nonlinear guides. Each guide keeps its own idler field. Difference-frequency generation driven by the high-frequency weight comb adds the contribution of the current signal rail to that field. On the last visit a balanced eight-way combiner collects all idlers onto the native output bus.

Consider one input rail \(p\) and one pump tooth \(q\), with frequencies expressed in grid indices relative to their own carrier. The eight inputs \(n_j=p+8j\) generate eight distinct idler indices \(o_j=q-n_j\). Specify their desired coefficients as

\[
 t_j=\begin{cases} W_{o_j,n_j},&0\le o_j<64,\\0,&\text{otherwise}.\end{cases}
\]

Give guide \(i\) a relative signal delay \(d_i=iT/64\), where \(T=40\) ps. The additional pump phase \(\exp(-2\pi \mathrm{i}q d_i/T)\), conjugation of the delayed signal, and the balanced combiner give the transfer

\[
 H_{ji}=\frac{1}{\sqrt8}\exp[-2\pi\mathrm{i}(q-p-8j)i/64].
\]

The columns are orthonormal because advancing \(j\) by one advances the relative phase of adjacent guides by an eighth of a turn. The launched coefficient at site \(i\) is \(\exp(-2\pi\mathrm{i}q d_i/T)(H^\dagger t)_i\). Repeating this for all \(p\) and \(q=0,\ldots,126\) implements every entry of \(W\) and cancels all exterior idlers in the first-order model. The code corrects the known path losses, measures the complex router response in the model, and constrains finite-gate corrections to those same 127 teeth. Independent arrays of complex masks are supplied at the eight physical pump ports. [Complete-basis and energy checks across widths](../../results/monarch-8x8-1h/system/capacity.json) · [Finite-port compiler](../../results/monarch-8x8-1h/system/crt.py) · [Band-limited gate correction](../../results/monarch-8x8-1h/system/guard_compile.py)

The factor \(1/\sqrt8\) is the passive transfer of each path into the accepted combiner port. Inverting the eight-way transform preserves the *sum* of squared pump amplitudes. The cancellation exploits the eight physical difference frequencies jointly. Excess combiner insertion, finite extinction, pump loss, SOA noise and control energy still count. Each vector uses 64 guide transits and represents 4,096 useful MACs, or **64 useful dense MACs per transit**. The pump union spans 3.15 THz. An ideal residue sorter needs at most 120 populated teeth on a given visit. Finite-port calibration can use the full 127-address grid. There are up to 1,016 separately supplied complex modal amplitudes across the eight guides in one visit and up to 8,128 slots per resident program. These numbers measure separate resources.

## Relation to a one-shot 8 × 8 tile and to Monarch

A strict tile can accept one strided set of eight inputs and emit eight independently weighted outputs. A guide with contiguous native input and output indices on the same uniform grid normally shares a pump on each equal-sum antidiagonal. Unequal strides or coprime residue groups make all 64 input–output pair sums distinct.

One exact strict-tile system uses mod-8 input groups and mod-9 output groups. If two input–output pairs within one group share a pump address, their frequency differences are divisible by both 8 and 9. The difference is smaller than 72, so the pairs coincide. Eight guides and a ninth bypass route all 72 tiles in nine visits; one output group has eight teeth and the other eight have seven each. The native contiguous 64-tooth interface closes exactly. Both fine routers need a physical finite-packet treatment. [Physical address and spur audit](../../results/monarch-8x8-1h/algebra/crt-basis.jsonl)

In a shallow two-bank Monarch implementation, an input group communicates only one scalar to each output group. Each corresponding 8 × 8 submatrix has rank at most one. Exact alternatives include eight additive rank-one terms per block, deeper serial products, and the eight-guide cooperative construction above. The cooperative construction is a spatial version of Fourier-coded Hankel multiplication. It halves the number of lossy guide visits relative to the four-guide static-input reference. Both use a broadband output combiner. Compared with the strict coprime tile, the cooperative design removes the output frequency router and its temporal wrapper. It uses up to 127 pump teeth per guide and operates collectively across the guides. [Monarch approximation, deeper products and counterexamples](../../results/monarch-8x8-1h/algebra/README.md) · [Original Monarch paper](https://arxiv.org/abs/2204.00595)

## Physical timing and scaling

A 50:50 input split and a delay produce two adjacent copies. This costs 3.01 dB in each copy. The ideal eight-tap input sorter has 35 ps of impulse support. The remaining flat portion is 45 ps long. Carrying 44.375 ps of signal lets the eight sites use delays from 0 to 4.375 ps throughout one common idler/pump window. Centering the capture leaves **0.3125 ps per edge**. The physical simulations include the finite splice and capture gates. Each signal hop has a positive base flight time plus the difference between adjacent site delays. Returning signal sidebands, residual pump and local idlers are propagated. The 200 ps lap and 100 ps internal slot permit two interleaved vectors. With one clear lap per eight useful laps, the uniform vector issue period is 900 ps. A distinct 160 ps lap calculation gives 720 ps issue subject to shorter gates and routes. [Timing, switches and packed sites](../../results/monarch-8x8-1h/fabric/README.md)

For \(N=GK\) with \(G\geq K\), sort into \(G\) residue classes, retain \(K\) input teeth per class and use \(K\) phase-coded guides with \(d_i=iT/N\). The same proof gives a \(K\)-point DFT at each \((p,q)\). A nonfactorable width can use a larger rectangular internal index set with the unused coordinates dark and the corresponding outputs set to zero. For balanced factors the numbers of guides, native ports, returns, branch couplers, gates and phase controls scale as \(O(\sqrt N)\), assuming shared broadband elements. The external pump program still stores a dense matrix. For 128 inputs, 16 groups and eight guides use 255 pump frequencies and a 6.35 THz aperture at 25 GHz. For 256 inputs, 16 groups and 16 guides use 511 frequencies and 6.375 THz at 12.5 GHz. These are algebraic scaling points. Longer loops, physically loaded conversion and yield at those widths require separate evaluation. [Calculated spectrum and work](../../results/monarch-8x8-1h/system/capacity.json)

A second input implementation sorts only two or four residue classes and splits each class onto delayed spatial copies. A splitter-only limit puts the entire comb on each rail. All three options can retain the same optical input and output. The two-way version trades a simpler input device for 32 active data teeth per guide. The splitter-only version approaches the archived Fourier implementation. [Partial-sorter basis and component study](../../results/monarch-8x8-1h/fabric/hybrid-basis.csv)
