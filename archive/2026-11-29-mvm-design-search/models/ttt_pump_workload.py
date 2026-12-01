"""Price local forward MVMs across repeated optical MLP calls."""
from dataclasses import asdict

from resident_pump_energy import MVMCall, PumpRead, ReturnPath, evaluate


def add_workload_arguments(parser):
    parser.add_argument("--mlp-passes", type=int, default=17, help="Model passes per cold run")
    parser.add_argument("--pump-return-trips", type=int, default=1, help="Complete trips between reads of the same physical slot")
    parser.add_argument("--pump-return-loss-db", type=float, default=.8, help="Passive loss per complete pump trip")
    parser.add_argument("--pump-mode-retention", type=float, default=.99, help="Assumed usable power fraction directly after a read")
    parser.add_argument("--pump-refill-efficiency", type=float, default=.25, help="Wall-to-delivered coherent top-up efficiency")
    parser.add_argument("--pump-hold-pj", type=float, default=0., help="Extra electrical pJ per stored program rail per trip")


def workload_options(args):
    if args.mlp_passes < 1 or args.pump_return_trips < 1 or not 0 <= args.pump_mode_retention <= 1:
        raise ValueError("Choose positive MLP passes and trip counts and mode retention between zero and one.")
    ReturnPath(args.pump_return_loss_db, refill_efficiency=args.pump_refill_efficiency,
               hold_wall_pj_per_trip=args.pump_hold_pj)
    return dict(passes=args.mlp_passes, trips=args.pump_return_trips, loss_db=args.pump_return_loss_db,
                retention=args.pump_mode_retention, refill_efficiency=args.pump_refill_efficiency,
                hold_wall_pj=args.pump_hold_pj)


def _trace(n, optical_rails, nonpump_wall_pj, passes, gap, path, retention, adaptive):
    # Each entry has its own physical store. A tick indexes the pass; the
    # within-pass phase of a given store is identical on its successive reads.
    banks = ("first", "second") if not adaptive else (
        "old_first", "old_second", "updated_first", "updated_second")
    paths = {f"{bank}/{rail}": path for bank in banks for rail in optical_rails}

    def events():
        for step in range(passes):
            for bank in banks:
                version = step + int(bank.startswith("updated")) if adaptive else 0
                pumps = tuple(PumpRead(f"{bank}/{rail}", "fixed" if rail == "reference" else version,
                                       energy, retention) for rail, energy in optical_rails.items())
                yield MVMCall(step*gap, n*n, nonpump_wall_pj, pumps)

    return evaluate(events(), paths)


def workload_panel(widths, fwm_controls, *, passes=17, trips=1, loss_db=.8, retention=.99,
                   refill_efficiency=.25, hold_wall_pj=0., launch_efficiency=.25):
    """Two frozen forward banks and the separate old/new forward readers in optical TTT.

    The SFG mask train or FWM factor train at each bank is a distinct stored
    program. Collapsing its pulses into one energy sum assumes that every slot
    returns to its own encounter with the specified energy-weighted retention.
    """
    if type(passes) is not int or passes < 1 or type(trips) is not int or trips < 1:
        raise ValueError("Use at least one model pass and one complete return trip.")
    path = ReturnPath(loss_db, launch_efficiency=launch_efficiency,
                      refill_efficiency=refill_efficiency, hold_wall_pj_per_trip=hold_wall_pj)
    control_ratio = fwm_controls["reference_mw"]*fwm_controls["reference_packet_ps"]
    control_ratio /= (fwm_controls["total_weight_mw"]*fwm_controls["programmed_packet_ps"]
                      + fwm_controls["reference_mw"]*fwm_controls["reference_packet_ps"])
    panel = []
    for row in widths:
        n = row["width"]
        families = {}
        for name, fresh in (("single_sfg", row["sfg_stored"]["4"]),
                            ("grouped_sfg", row["sfg_grouped"]["4"]),
                            ("serial_fwm_balanced", row["serial_fwm_balanced"])):
            # Recover optical energy at the guide from the matched fresh ledger.
            pump = fresh["pump_wall_pj"] * launch_efficiency
            rails = {"weights": pump}
            if name == "serial_fwm_balanced":
                rails = {"weights": pump*(1-control_ratio), "reference": pump*control_ratio}
            family = {"fresh_fj_mac": fresh["electrical_fj_mac"]}
            for role, adaptive in (("frozen_mlp", False), ("adaptive_forward", True)):
                ledger = _trace(n, rails, fresh["coherent_gain_wall_pj"], passes, trips,
                                path, retention, adaptive)
                family[role] = {key: value for key, value in ledger.items() if key != "per_bank"}
                # Every bank with the same role has the same event schedule in these examples.
                bank = "old_first" if adaptive else "first"
                family[role]["example_bank"] = {
                    rail: ledger["per_bank"][f"{bank}/{rail}"] for rail in rails}
            families[name] = family
        panel.append(dict(width=n, families=families))
    return dict(
        assumptions=dict(model_passes=passes, complete_return_trips_between_reads=trips,
                         assumed_in_mode_power_retention_per_interaction=retention,
                         return_path=asdict(path), sfg_slope_multiple=4., available_sfg_gain_db=20.),
        accounting="Cold fill once per physical bank and compiled version. At a compatible return, "
                   "replace the lost optical energy at the refill wall efficiency, or reload when cheaper. "
                   "Keep every call's signal-restoration rail. Prices use the matched weak-field "
                   "operating points and simple, ideal coherent refill. Zero default overhead makes "
                   "them partial electrical estimates. Mode retention and loop loss are sensitivities.",
        workload="One local square MVM per bank read. Each frozen pass uses two distinct resident "
                 "forward matrices on new activations. The adaptive example uses both old forward "
                 "weights for a key prediction and their updated versions on dedicated query readers. "
                 "Each update changes the complete compiled version. Its fixed FWM reference train "
                 "can return even when weights change. Only like-numbered pulse slots on the same "
                 "physical bank receive credit across MVMs. Elapsed trips refer to each bank's "
                 "revisit period, including time spent waiting for other layers/heads. Replicated "
                 "cores have independent cold fills and read times.",
        scope="MVM pump and signal-restoration energy only. Whole-token energy also requires "
              "adjoints, programming and writes, activations, other projections, control, routing, "
              "and actual retention/latency. Nonlinear accuracy and native gain remain separate.",
        widths=panel)
