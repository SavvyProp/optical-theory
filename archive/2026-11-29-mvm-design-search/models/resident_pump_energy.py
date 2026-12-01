"""Charge programmed optical pumps to an ordered schedule of MVM reads.

The resident model restores the desired waveform before every read. It grants
ideal recovery of the surviving coherent-mode energy and prices replacement
energy at the specified wall efficiency. Actual coherent injection, mode
correction, noise, amplification and timing must be established in the device.

Each bank is one physical store, or one synchronously returned program of
pulses with an appropriate energy-weighted retention. Different layers, MVM
orientations or pump waveforms need different stores or program versions.
"""
from dataclasses import asdict, dataclass, fields
from math import isfinite


def _nonnegative(value):
    return isfinite(value) and value >= 0


@dataclass(frozen=True)
class ReturnPath:
    """Wall costs are pJ per bank event. Loss is power dB per complete trip.

    launch_efficiency and refill_efficiency include source and injection
    efficiencies to the same in-guide plane. load_wall_pj is the fixed cost
    of programming a cold pulse and applies to the fresh benchmark as well.
    hold_wall_pj_per_trip prices optional active storage between reads.
    refill_wall_pj is charged once for a nonzero replenishment.
    max_idle_trips bounds the complete round trips between compatible reads.
    A read off the store's return clock requires a new launch.
    """
    loss_db_per_trip: float
    launch_efficiency: float = .25
    refill_efficiency: float = .25
    hold_wall_pj_per_trip: float = 0.
    load_wall_pj: float = 0.
    refill_wall_pj: float = 0.
    max_idle_trips: int | None = None
    return_period_ticks: int = 1

    def __post_init__(self):
        if not all(_nonnegative(v) for v in (self.loss_db_per_trip, self.hold_wall_pj_per_trip,
                                             self.load_wall_pj, self.refill_wall_pj)):
            raise ValueError("Return loss and pump overheads must be finite and nonnegative.")
        if not all(0 < v <= 1 for v in (self.launch_efficiency, self.refill_efficiency)):
            raise ValueError("Pump launch and refill efficiencies must be in (0, 1].")
        if self.max_idle_trips is not None and (type(self.max_idle_trips) is not int
                                                or self.max_idle_trips < 0):
            raise ValueError("max_idle_trips must be a nonnegative integer or None.")
        if type(self.return_period_ticks) is not int or self.return_period_ticks < 1:
            raise ValueError("A return period must span at least one integer tick.")


@dataclass(frozen=True)
class PumpRead:
    bank: str
    version: int | str
    optical_pj: float  # target incident pulse energy, before this read
    mode_retention: float = 1.  # fraction remaining in this mode immediately after this read

    def __post_init__(self):
        if not isinstance(self.bank, str) or not self.bank or type(self.version) not in (str, int):
            raise ValueError("Specify a bank name and an integer or string program version.")
        if not _nonnegative(self.optical_pj) or not 0 <= self.mode_retention <= 1:
            raise ValueError("A read needs finite nonnegative pulse energy and mode retention in [0, 1].")


@dataclass(frozen=True)
class MVMCall:
    """Use zero useful MACs for a subevent already counted in another record."""
    tick: int
    useful_macs: int
    nonpump_wall_pj: float
    pumps: tuple[PumpRead, ...]
    invalidate: tuple[str, ...] = ()  # explicit eviction before this call


@dataclass
class _Ledger:
    cold_loads: int = 0
    reuse_reads: int = 0
    return_trips: int = 0
    recovered_optical_pj: float = 0.
    cold_launch_wall_pj: float = 0.
    refill_wall_pj: float = 0.
    path_and_program_wall_pj: float = 0.
    fresh_pump_wall_pj: float = 0.

    @property
    def pump_wall_pj(self):
        return self.cold_launch_wall_pj + self.refill_wall_pj + self.path_and_program_wall_pj

    def record(self, read, path, previous, tick):
        fresh_optical_wall = read.optical_pj / path.launch_efficiency
        fresh = fresh_optical_wall + path.load_wall_pj
        self.fresh_pump_wall_pj += fresh
        if previous is not None:
            last_tick, last = previous
            trips, offset = divmod(tick - last_tick, path.return_period_ticks)
            can_return = (last.version == read.version and offset == 0 and
                          (path.max_idle_trips is None or trips <= path.max_idle_trips))
            if can_return:
                # Conversion acts once on the previous read. Passive loss acts
                # on every trip to this read, including idle trips in between.
                retained = last.optical_pj * last.mode_retention * 10.**(-path.loss_db_per_trip*trips/10)
                recovered = min(read.optical_pj, retained)
                refill = (read.optical_pj - recovered) / path.refill_efficiency
                overhead = trips * path.hold_wall_pj_per_trip + (path.refill_wall_pj if refill > 0 else 0.)
                if recovered > 0 and refill + overhead < fresh:
                    self.reuse_reads += 1
                    self.return_trips += trips
                    self.recovered_optical_pj += recovered
                    self.refill_wall_pj += refill
                    self.path_and_program_wall_pj += overhead
                    return
        self.cold_loads += 1
        self.cold_launch_wall_pj += fresh_optical_wall
        self.path_and_program_wall_pj += path.load_wall_pj


def evaluate(calls, paths):
    """Price the schedule and its fresh-pump counterpart from cold start.

    A known schedule allows discarding a pulse immediately after its final
    useful read, including before a long hold if reloading is cheaper.
    The final residual earns no energy credit. All per-call non-pump costs
    are charged in full. Multiple events can share a tick on distinct banks.
    """
    ledgers = {}
    stored = {}
    banks_read_now = set()
    last_tick = -1
    records = macs = 0
    nonpump = 0.
    for call in calls:
        if type(call.tick) is not int or call.tick < 0 or call.tick < last_tick:
            raise ValueError("Supply nonnegative ticks in chronological order.")
        if type(call.useful_macs) is not int or call.useful_macs < 0 or not _nonnegative(call.nonpump_wall_pj):
            raise ValueError("MAC counts and finite non-pump wall costs must be nonnegative.")
        if call.tick > last_tick:
            banks_read_now.clear()
        for bank in call.invalidate:
            if bank not in paths:
                raise ValueError(f"Unknown pump bank to invalidate: {bank}")
            stored.pop(bank, None)
        for read in call.pumps:
            if read.bank not in paths or read.bank in banks_read_now:
                raise ValueError(f"Each pump bank needs a path and at most one read per tick: {read.bank}")
            if read.bank not in ledgers:
                ledgers[read.bank] = _Ledger()
            ledgers[read.bank].record(read, paths[read.bank], stored.get(read.bank), call.tick)
            stored[read.bank] = call.tick, read
            banks_read_now.add(read.bank)
        last_tick = call.tick
        records += 1
        macs += call.useful_macs
        nonpump += call.nonpump_wall_pj
    if not macs:
        raise ValueError("The complete schedule must perform at least one useful MAC.")
    per_bank = {bank: dict(asdict(ledger), pump_wall_pj=ledger.pump_wall_pj)
                for bank, ledger in ledgers.items()}
    totals = {field.name: sum(row[field.name] for row in per_bank.values())
              for field in fields(_Ledger)}
    totals["pump_wall_pj"] = sum(ledger.pump_wall_pj for ledger in ledgers.values())
    wall = totals["pump_wall_pj"] + nonpump
    return dict(calls=records, useful_macs=macs, nonpump_wall_pj=nonpump, **totals,
                total_wall_pj=wall, wall_fj_per_mac=1000*wall/macs,
                fresh_wall_fj_per_mac=1000*(totals["fresh_pump_wall_pj"]+nonpump)/macs,
                per_bank=per_bank)
