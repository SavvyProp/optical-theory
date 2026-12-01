"""Count independently addressable pump frequencies before an optical MVM trial."""
import math

CAPS = (128, 256, 516)


def _record(n, data_pitch, local, source, pitch, raw, selected, **extra):
    return dict(pump_teeth=int(local), source_teeth=int(source), pump_pitch_ghz=pitch,
                pump_span_thz=(local-1)*pitch/1000, source_span_thz=(source-1)*pitch/1000,
                data_teeth=n, output_teeth=n, data_pitch_ghz=data_pitch,
                data_span_thz=(n-1)*data_pitch/1000, raw_idler_bins=raw,
                raw_idler_span_thz=(raw-1)*pitch/1000 if raw is not None else None,
                selected_idler_bins=selected, **extra)


def spectrum(provider, config, n):
    """Count distinct source addresses across pump centers, before spatial replication."""
    c = config.get("settings", config)
    family = config.get("design", provider)
    native = c.get("data_pitch_ghz", 50. if n == 128 else 25.)
    if provider in ("capacity_hankel","capacity_stripes"):
        from importlib import import_module
        g = import_module(provider).spectrum(c)
        selected = g.get("selected_idler_bins")
        if provider=="capacity_hankel":
            selected = c["width"] if c["kind"]=="ordinary" else g["raw_idler_teeth"]
        r = _record(n,g["data_pitch_ghz"],g["local_teeth"],g["source_teeth"],g["pump_pitch_ghz"],
                    g["raw_idler_teeth"],selected)
        r.update(pump_span_thz=g["local_span_thz"], source_span_thz=g["source_span_thz"],
                 raw_idler_span_thz=g["raw_idler_span_thz"])
        return r
    if family in ("search_rows","wide","wide robust","selective SFG"):
        rows = c["rows"]
        cols = c.get("columns",n)
        stride = rows if c["encoding"]=="real" else rows//2
        pitch = native/stride
        single = c.get("projection")=="single"
        selected = rows//2 if single else rows
        local = (cols-1)*stride+selected
        # Source centers shift by the data stripe width to keep partial idlers coincident.
        # The contiguous pump bands touch/overlap for every supported encoding.
        source = local+(n-cols)*stride
        return _record(n,native,local,source,pitch,local+(cols-1)*stride,selected)
    if provider=="search_hankel":
        w = c["width"]
        cyclic = bool(c.get("cyclic"))
        local = w if cyclic else 2*w-1
        source = n if cyclic else n+w-1
        raw = local+w-1
        return _record(n,native,local,source,native,raw,raw if cyclic else w)
    if family=="native DFG":
        return _record(n,native,n+1,n+1,native,None,1)
    if family=="pair":
        return _record(n,native,2*n-1,2*n-1,native,None,n)
    raise ValueError(f"No verified pump frequency inventory for {provider}/{family}")


def eligibility(spec, caps=CAPS, narrow_thz=6.5, wide_thz=12.8, min_pitch_ghz=12.5):
    for key in ("pump_teeth","source_teeth","pump_pitch_ghz","pump_span_thz","source_span_thz"):
        if not math.isfinite(spec[key]) or spec[key] <= 0:
            raise ValueError(f"Invalid comb budget field {key}")
    if spec["source_teeth"] < spec["pump_teeth"] or spec["source_span_thz"]+1e-9 < spec["pump_span_thz"]:
        raise ValueError("Local pump cannot exceed the union of pump sources")
    if spec["pump_pitch_ghz"]+1e-9 < min_pitch_ghz:
        return [], "unresolved pitch"
    span = max(spec["pump_span_thz"],spec["source_span_thz"])
    if span > wide_thz+1e-9:
        return [], "outside bandwidth"
    matches = [cap for cap in caps if max(spec["pump_teeth"],spec["source_teeth"]) <= cap]
    return matches, (f"{narrow_thz:g} THz" if span<=narrow_thz+1e-9 else f"{wide_thz:g} THz")
