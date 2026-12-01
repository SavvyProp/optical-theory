# Optical MVM architecture proposal 1 of 1

Read the repository README and the relevant archived designs. Propose one full-width, size-parametric architecture for a fresh arbitrary signed-real matrix. Explain what changes in the physics or representation and what observation would falsify it. Track useful work per nonlinear guide, total parts and visits, electrical fJ/MAC and precision. The emitted comb must directly feed an identical stage. Identify any receiver, writer, gain, translation or clocking required. For a cascade candidate, cover the worst loaded native tooth's loss with at least 0 dB net available power gain relative to the intended Wx. Operate at unity field scale, account for amplifier saturation, noise and electrical power, and include restoration in the energy ledger once. State the operating range and evidence. A powered converter or native comb writer can supply restoration. Identify any O/E/O path.

Sample widths [8, 24, 48]. Pump ceiling 64 teeth, pitch 25.0 GHz, usable span 6.5 THz. A design without a loaded gain budget remains unverified for cascading, even if its algebra passes. Rate physical handoff, cascade precision and complete-stage energy separately.

Starting evidence: the half-slot masked Hankel construction gives the correct signed readout on a two-tooth swap, but cascading its unprojected optical fields gives twice the desired amplitude. Full-slot Fourier cancellation is a control.

Historical single-stage estimates with different hardware assumptions. These rankings have no common loaded gain qualification.

{
  "row iq": {
    "id": "b3096e619e4a3ec6",
    "dimension": 256,
    "energy_fj_mac": 4.386149735213942,
    "dense_rms": 0.09869496730089915,
    "pump_teeth": 514,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "Hankel optical": {
    "id": "25d3d2db16061d66",
    "dimension": 128,
    "energy_fj_mac": 8.562357534065892,
    "dense_rms": 0.09605141863955387,
    "pump_teeth": 191,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "Hankel local-charge": {
    "id": "640d831cfc40bd72",
    "dimension": 128,
    "energy_fj_mac": 9.994625807741054,
    "dense_rms": 0.09106233693479367,
    "pump_teeth": 255,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "column-stripe row": {
    "id": "9206e867a973236e",
    "dimension": 256,
    "energy_fj_mac": 7.2609682527159745,
    "dense_rms": 0.08654893939761425,
    "pump_teeth": 258,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "row real": {
    "id": "44af486c932c0387",
    "dimension": 256,
    "energy_fj_mac": 6.128268931788834,
    "dense_rms": 0.09110967742189865,
    "pump_teeth": 512,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "circular optical": {
    "id": "ff8828371b273712",
    "dimension": 128,
    "energy_fj_mac": 9.414196969749861,
    "dense_rms": 0.09721758977936809,
    "pump_teeth": 128,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "Hankel ordinary optical": {
    "id": "d07d64498fa79b78",
    "dimension": 256,
    "energy_fj_mac": 5.912937579415141,
    "dense_rms": 0.08756672795471877,
    "pump_teeth": 383,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "selective SFG": {
    "id": "1e7e0523044665d5",
    "dimension": 128,
    "energy_fj_mac": 7.289323786389929,
    "dense_rms": 0.09430678408649462,
    "pump_teeth": 516,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "Hankel ordinary local-charge": {
    "id": "99f61dc937141313",
    "dimension": 256,
    "energy_fj_mac": 8.79113042733004,
    "dense_rms": 0.09390464280977048,
    "pump_teeth": 127,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "wide": {
    "id": "a30aa3b99e6e641b",
    "dimension": 128,
    "energy_fj_mac": 8.9855518448656,
    "dense_rms": 0.0943923030536231,
    "pump_teeth": 516,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "Hankel dual optical": {
    "id": "6218532514b7370a",
    "dimension": 256,
    "energy_fj_mac": 6.844236600545774,
    "dense_rms": 0.0931806928373205,
    "pump_teeth": 512,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "Hankel circular local-charge": {
    "id": "e4a0d95c18f0642c",
    "dimension": 256,
    "energy_fj_mac": 18.767643625804986,
    "dense_rms": 0.08491698096733163,
    "pump_teeth": 128,
    "slope": 1.0,
    "rate_gvec_s": 1.0
  },
  "Hankel circular optical": {
    "id": "f5707d4b54613208",
    "dimension": 256,
    "energy_fj_mac": 8.229325377790229,
    "dense_rms": 0.09236121612483517,
    "pump_teeth": 256,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "Hankel dual local-charge": {
    "id": "20c45956c2668955",
    "dimension": 256,
    "energy_fj_mac": 13.120105982890703,
    "dense_rms": 0.08187251124017934,
    "pump_teeth": 128,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  },
  "wide robust": {
    "id": "5a1a2ad071330596",
    "dimension": 128,
    "energy_fj_mac": 179.58082385125527,
    "dense_rms": 0.09052576320222769,
    "pump_teeth": 258,
    "slope": 4.0,
    "rate_gvec_s": 1.0
  }
}

Use the archived serial repeated-Hankel multiplier as a fixed comparison. It feeds the selected idler back as the next data vector with a new programmable Hankel factor per visit. Compare the same native widths and source ceilings. Identify factor-generated tests and distinguish archival operating points from the matched run.

Submit a JSON object containing five nonempty strings: name, hypothesis, construction, falsifier, experiment. Available numerical screens: hankel-half, hankel-full, circulant-full-optical-fold. Only use a screen if its implemented construction matches your proposal. For a new architecture, you may implement a new evaluator in models/architecture_screen.py via the usual repo workflow and check it against an independent reference before submitting. Preserve the common test inputs and thresholds. If a model is missing, give the idea a new experiment name and describe the needed test. It will be preserved as unmodeled.

You can add gain_budgets to the proposal, one record per native width with a measured or modeled operating point. Use the schema in README.md under Identical optical data ports. Omit a record when the needed gain or load is unknown. The evaluator reports the missing evidence and required gain separately from algebraic precision. A round is a research record even when a design fails the constraints.

Write the JSON to /home/cadmium/projects/optical-theory/results/gain-aware-hankel-round/round-001/answer.json and run the following command from the shared workspace.

/home/cadmium/miniconda3/envs/decoherence/bin/python /home/cadmium/projects/optical-theory/models/architecture_loop.py submit /home/cadmium/projects/optical-theory/results/gain-aware-hankel-round --round 1 --proposal /home/cadmium/projects/optical-theory/results/gain-aware-hankel-round/round-001/answer.json

A saved result.json completes this round. If it already exists, skip this request.
