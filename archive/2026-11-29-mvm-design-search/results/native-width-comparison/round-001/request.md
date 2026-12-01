# Optical MVM architecture proposal 1 of 1

Read the repository README and the relevant archived designs. Propose one full-width, size-parametric architecture for a fresh arbitrary signed-real matrix. Explain what changes in the physics or representation and what observation would falsify it. Track useful work per nonlinear guide, total parts and visits, electrical fJ/MAC and precision. The emitted comb must directly feed an identical stage. Identify any receiver, writer, gain, translation or clocking required. For a cascade candidate, cover the worst loaded native tooth's loss with at least 0 dB net available power gain relative to the intended Wx. Operate at unity field scale, account for amplifier saturation, noise and electrical power, and include restoration in the energy ledger once. State the operating range and evidence. A powered converter or native comb writer can supply restoration. Identify any O/E/O path.

Sample widths [8, 16, 24, 32, 48, 64, 96, 128]. Pump ceiling 256 teeth, pitch 25.0 GHz, usable span 6.5 THz. A design without a loaded gain budget remains unverified for cascading, even if its algebra passes. Rate physical handoff, cascade precision and complete-stage energy separately.

10 fJ per useful real MAC is a viability reference. Retain candidates above it. Compare at the same native width, fresh supplied matrix, optical port brightness, precision, source limits and vector rate. Give pJ per completed vector, electrical fJ per useful MAC, total guide visits, installed guides at that rate and useful MAC/s per installed guide. Show how these quantities change when width doubles, and the best points each architecture can reach under the same pump-tooth and bandwidth caps. State other hardware needed, any unpriced rails and the scope of every estimate. Use a matched energy ratio only for comparable models.

Continue from this completed round. Read its numerical result and address a measured limitation in the proposed design.

{
  "directory": "/home/cadmium/projects/optical-theory/results/gain-aware-hankel-round/round-001",
  "name": "Recirculating SFG with a stored input and a coherently accumulated idler",
  "construction": "For any supplied N by N signed matrix, Fourier transform its cyclic diagonals into N complex N-tooth pump programs. Inject the ordered data comb once through a 50:50 splitter, one-period delay and time multiplexer to produce an internal two-period packet. In one shared SFG guide, each pump adds a linear convolution of the circulating input to a stored idler covering all 2N-1 bins. A fixed differential delay supplies the inter-visit phase ramp. Choose the cyclic program start of least pump energy and pre-emphasize for both loop losses. At extraction, apply the final phase ramp, shift the upper N-1 bins down by N spacings, add the two bands in phase, align the carrier to the data grid, extract one native period and restore its field amplitude. The data path has no receiver or electronic comb writer. The optical pump port needs independently controlled complex weights. Compare against feedback of the selected N-bin output as the next multiplicand in the archived serial Hankel loop.",
  "status": "screened",
  "qualified": false,
  "widths": [
    8,
    24,
    48
  ]
}

Use the archived serial repeated-Hankel multiplier as a fixed comparison. It feeds the selected idler back as the next data vector with a new programmable Hankel factor per visit. Compare the same native widths and source ceilings. Identify factor-generated tests and distinguish archival operating points from the matched run.

Submit a JSON object containing five nonempty strings: name, hypothesis, construction, falsifier, experiment. Available numerical screens: hankel-half, hankel-full, circulant-full-optical-fold, circulant-stored-field-optical-fold. Only use a screen if its implemented construction matches your proposal. For a new architecture, you may implement a new evaluator in models/architecture_screen.py via the usual repo workflow and check it against an independent reference before submitting. Preserve the common test inputs and thresholds. If a model is missing, give the idea a new experiment name and describe the needed test. It will be preserved as unmodeled.

You can add gain_budgets to the proposal, one record per native width with a measured or modeled operating point. Use the schema in README.md under Identical optical data ports. Omit a record when the needed gain or load is unknown. The evaluator reports the missing evidence and required gain separately from algebraic precision. A round is a research record even when a design fails the constraints.

Write the JSON to /home/cadmium/projects/optical-theory/results/native-width-comparison/round-001/answer.json and run the following command from the shared workspace.

/home/cadmium/miniconda3/envs/decoherence/bin/python /home/cadmium/projects/optical-theory/models/architecture_loop.py submit /home/cadmium/projects/optical-theory/results/native-width-comparison --round 1 --proposal /home/cadmium/projects/optical-theory/results/native-width-comparison/round-001/answer.json

A saved result.json completes this round. If it already exists, skip this request.
