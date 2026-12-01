---
name: optimize-optical-mvm
description: Run or revise the archived numerical and agent-guided search for dense optical MVM architectures, including spatial-WDM ports, energy, precision, throughput and area.
---

# Optimize an optical MVM

For the selected half-rail complex multiplier, use the [active architecture and replay commands](../../../half-rail/README.md), the [adjoint and write model](../../../half-rail/gradient.md) and the [space, time and energy controls](../../half-rail-controls/README.md). A 64-row step still uses eight full native input rails. Report cold and resident energy separately for each matrix version.

For earlier broad architecture searches, the research workspace is `archive/2026-11-29-mvm-design-search/` under the project root. Read the [full optimizer skill](../../2026-11-29-mvm-design-search/skills/optimize-optical-mvm/SKILL.md) and use that snapshot directory as the repository root for its relative commands, source references and imports. Use a fresh output directory for a new run.

For a historical energy search of the **signed-real 1024 × 1024 eight-rail Hankel multiplier**, run `python models/run_mvm_search.py --eight-rail-energy --seconds SECONDS --output NEW_DIRECTORY` from that snapshot. The [material and electrical replay](../../eight-rail-energy-3h/README.md) compiles the full matrix, propagates two noisy optical stages and prices fresh injected pump field, scheduled RF, and optical return loss separately. Compare at fixed input brightness, weight reuse and precision. Keep measured device constraints, cross-device projections and excluded preparation/control costs visible when reporting energy.

Use the supplied on-chip pump boundary for the primary energy objective. Count the optical energy injected into the weight and gain reservoirs for their cold fills and top-ups, plus actual RF and other priced electrical loads. Pump-source electricity and fresh delivery to the chip are upstream. Propagate any physical on-chip or external round-trip loss in the feedback model because it determines the refill energy. Select `--pump-boundary electrical` for a separate source-electricity scenario or historical reproduction. Completed records retain their recorded source and delivery assumptions.
