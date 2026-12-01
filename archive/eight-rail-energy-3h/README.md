# Energy optimization of the 1024 × 1024 eight-rail MVM

The [component design](../2026-12-01-before-half-rail/previous-overview.md) uses 128 type-II DFG waveguides. Over 66 visits, each pair of guides applies one arbitrary signed-real 128 × 128 block to a frequency comb. The full array performs 1,048,576 useful real MACs per vector. The two-stage replay passes the emitted field, including its noise and out-of-band residual, to a separately programmed matrix at the same native brightness. The timed campaign uses the 24 GHz comb and the 6.7 ns issue interval.

## Completed three-hour campaign

Four overlapping streams proposed new trials for three hours, from 07:37:16 to 10:37:16 UTC on November 29, 2026. The final in-flight replay finished at 10:39:43 UTC. Of **659 trials**, **608** completed two physical waveform stages. Forty exceeded the compiler’s pump range, five placed an optical pair too close to a phase-matching null, and six missed RF timing or isolation. There were **306 agent-proposed trials**, 114 adaptive mutations, 61 exploration draws, 57 controls, 47 intermediate validation trials and 74 frozen-finalist trials. The additional two 96-vector bursts, matched source and package probes and supplementary topology and gain studies are separate from this count. One controller resumed from a checkpoint during the search while another stream continued generating results. [Completed time and trial ledger](search-summary.json) · [Controller restart](run/restarts.jsonl) · [All grouped operating points](all-finalists.csv) · [Frozen finalists on reserved matrix seeds](blind-finalists.csv)

## Calibrating the energy estimate

The optimizer takes a named material card with its two native-mode loss rates, pump propagation loss, normalized SFG efficiency and three group indices. Available second-order dispersion is propagated through both the conversion and repeated native optical paths. Conversion to DFG coupling uses photon-flux normalization and the physical word duration. A peak or external efficiency measured on a different process must first be related to these internal units and reference planes. Each card identifies its source and which properties carry over from another device. [Material cards](materials/cards.json) · [Propagator](replay.py)

One stage records actual optical energy at the replenishment coupler for the first matrix fill and subsequent top-ups, the cold and steady pumps for the input and row amplifiers, the terminated RF load, and the native signal energy. The primary chip metric charges delivered optical pump joules and electrical RF energy. The archived wall-plug comparison assumed 10% pump-source efficiency and 1.5 dB of fresh delivery loss. Its standard package assumed 3.3 dB of round-trip loss, 65% dynamic RF efficiency, 96 vectors per matrix and 2,048 uses per amplifier reservoir. The pump-loop loss changes the optical propagation and is replayed. Pump-source efficiency changes the electricity needed to deliver that simulated optical field. General comb preparation, controller power and cooling require separate measurements. [Electrical accounting, boundaries and precedents](accounting.md)

The separate native return ledger prices each passive spiral, mode coupler, pump access, fast electrode and frame selector at the geometry of that trial. A fourth-port option routes the error through the existing release switch and restores the removed selector's delay in passive waveguide. The measured nonlinear and switch dimensions, component assumptions, occupied-area estimates, timing, port checks and matched forward comparisons are recorded together. [Native return, footprint and switching study](native-layout.md)

## Search and replay

The [paper-facing results](../2026-12-01-before-half-rail/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/energy-optimization/README.md) include a 96-vector resident-weight validation. The standard search entry point starts both error-port topologies from reference, derated, and dispersion-compensated ridge assumptions. It also tests a longer chirped grating with its changed spectral conversion. [Chirped-guide study](qualification/chirped-grating/README.md) · [Cross-search, trace-priced finalist comparison](finalists.py)

Run from the repository root in a Python environment with NumPy and SciPy. The campaign selects a guide length near the all-pair weak-conversion optimum for each material, then explores length, input and row amplifier settings, mask scale, RF switch length and feedback using full optical replays. Neural-network models and a particular training task are outside this forward-read workload. The released input, weight and output interfaces stay all optical. Spectrally concentrated inputs and held-out matrix pairs probe generality. Precision, gain and electricity are recorded separately for every configuration.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python archive/2026-11-29-mvm-design-search/models/run_mvm_search.py \
  --eight-rail-energy --seconds 10800 --output /tmp/new-eight-rail-search
python archive/eight-rail-energy-3h/replay.py \
  --config archive/eight-rail-energy-3h/qualification/current.config.json \
  --out /tmp/eight-rail-reference.json
python archive/eight-rail-energy-3h/test_ledger.py
```

The [campaign state](run/campaign.json) records elapsed time and completed trials, the [trial journal](run/trials.jsonl) records each decision and result, and the [initial all-pair length grid](run/length-screen.csv) is a screening calculation. Source assumptions, precision, margin, and comparisons across independent seeds are needed to interpret the trial journal. JSON files in the campaign's `proposals/` directory record the reasons for additional experiments suggested as evidence arrived. The controller writes each configuration before starting it and writes each full optical record via atomic rename. Use the same directory to resume after an interruption.
