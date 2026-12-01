# Optical MVM architecture proposal 2 of 2

Read the repository README and the relevant archived designs. Propose one full-width, size-parametric architecture for a fresh arbitrary signed-real matrix. Explain what changes in the physics or representation and what observation would falsify it. Track useful work per nonlinear guide, total parts and visits, electrical fJ/MAC and precision. The emitted comb must directly feed an identical stage. Identify any receiver, writer, gain, translation or clocking required. Distinguish modeled figures from open assumptions.

Sample widths [8, 24, 48]. Pump ceiling 64 teeth, pitch 25.0 GHz, usable span 6.5 THz. The algebraic screen does not qualify a physical handoff or the <10 fJ/MAC energy target.

Use the numerical feedback below to revise the construction, investigate a failure or propose an alternative. Earlier rounds remain in the run directory.

Previous proposal

{
  "name": "Full-slot masked Hankel with optical summation",
  "hypothesis": "Running all N Fourier masks can cancel the unwanted quadrature that spoils the half-slot swap, so two independent dense stages compose in the ideal aligned field.",
  "construction": "For each input column apply its fixed full-DFT phase. Generate all N central idlers using 2N-1 pump teeth per visit, accumulate the N complete partial fields with registered phase, then translate, reorder and restore the N-tooth comb. No intermediate signal receiver is assumed. The full physical loss and restoration cost are open.",
  "falsifier": "Compare full complex transfer on all basis inputs and the product for independent dense matrices. Check whether the 64-tooth budget still admits the full-width design at N=48.",
  "experiment": "hankel-full"
}


Independent evaluator output

{
  "experiment": "hankel-full",
  "status": "screened",
  "seed": 271828,
  "field_tolerance": 1e-10,
  "tooth_cap": 64,
  "pump_pitch_ghz": 25.0,
  "pump_span_limit_thz": 6.5,
  "widths": [
    {
      "width": 8,
      "status": "screened",
      "guide_visits": 8,
      "pump_teeth": 15,
      "raw_idler_teeth": 22,
      "raw_idler_span_thz": 0.525,
      "pump_span_thz": 0.35,
      "within_pump_budget": true,
      "single_stage_relative_error": 7.898040806877018e-16,
      "cascade_relative_error": 1.1589625347257008e-15,
      "complex_field_pass": true
    },
    {
      "width": 24,
      "status": "screened",
      "guide_visits": 24,
      "pump_teeth": 47,
      "raw_idler_teeth": 70,
      "raw_idler_span_thz": 1.725,
      "pump_span_thz": 1.15,
      "within_pump_budget": true,
      "single_stage_relative_error": 3.2684030847398264e-15,
      "cascade_relative_error": 4.8272093952987155e-15,
      "complex_field_pass": true
    },
    {
      "width": 48,
      "status": "screened",
      "guide_visits": 48,
      "pump_teeth": 95,
      "raw_idler_teeth": 142,
      "raw_idler_span_thz": 3.525,
      "pump_span_thz": 2.35,
      "within_pump_budget": false,
      "single_stage_relative_error": 7.41009010685385e-15,
      "cascade_relative_error": 1.0259621812717254e-14,
      "complex_field_pass": true
    }
  ],
  "swap": {
    "single_stage_relative_error": 6.123233995736766e-17,
    "cascade_relative_error": 0.0,
    "first_stage_real": [
      0.0,
      1.0
    ],
    "first_stage_imag": [
      0.0,
      -6.123233995736766e-17
    ],
    "second_stage_real": [
      1.0,
      0.0
    ],
    "second_stage_imag": [
      0.0,
      0.0
    ],
    "complex_field_pass": true
  },
  "physical": {
    "energy_fj_per_mac": null,
    "optical_handoff_verified": false,
    "assumptions": [
      "Weak linear SFG in the supplied weight field, with ideal phase and timing.",
      "Ideal filtering, carrier alignment, tooth order and calibrated unit field gain.",
      "Full complex fields enter the next independent stage without a quadrature projection."
    ],
    "unpriced": "Input distribution, phase-registered temporal summation, output-band translation, gain, loss, phase errors and noise."
  }
}


Submit a JSON object containing five nonempty strings: name, hypothesis, construction, falsifier, experiment. Available numerical screens: hankel-half, hankel-full, circulant-full-optical-fold. Only use a screen if its implemented construction matches your proposal. For a new architecture, you may implement a new evaluator in models/architecture_screen.py via the usual repo workflow and check it against an independent reference before submitting. Preserve the common test inputs and thresholds. If a model is missing, give the idea a new experiment name and describe the needed test. It will be preserved as unmodeled.

Write the JSON to /home/cadmium/projects/optical-theory/work/architecture-session-demo/round-002/answer.json and run the following command from the shared workspace.

/home/cadmium/miniconda3/envs/decoherence/bin/python /home/cadmium/projects/optical-theory/models/architecture_loop.py submit /home/cadmium/projects/optical-theory/work/architecture-session-demo --round 2 --proposal /home/cadmium/projects/optical-theory/work/architecture-session-demo/round-002/answer.json

A saved result.json completes this round. If it already exists, skip this request.
