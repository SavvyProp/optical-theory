"""Load the archived reference encoders without copying or modifying their sources."""
import importlib
import sys
import tarfile
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType


@lru_cache(maxsize=1)
def compilers():
    bundle = Path(__file__).resolve().parents[1] / "archive/2026-11-25-mvm/archive/sources.tar.xz"
    members = (
        "simulation_notes/matmul_power_budget.py", "simulation_notes/fbg_accumulator.py",
        "simulation_notes/layer_cascade_screen.py", "simulation_notes/amplitude_reference.py",
        "simulation_notes/reference_power_optimum.py", "hankel_monarch/hankel_pair_sum_checks.py",
    )
    # Only these named regular files are copied. All imported definitions then
    # live in this process, as they would after importing an installed package.
    with TemporaryDirectory(prefix="optical-mvm-compilers-") as directory, tarfile.open(bundle) as archived:
        for member in members:
            info = archived.getmember(member)
            if not info.isfile():
                raise ValueError(f"Expected an archived Python source: {member}")
            Path(directory, Path(member).name).write_bytes(archived.extractfile(info).read())
        namespace = "_optical_mvm_bundled"
        package = ModuleType(namespace)
        package.__path__ = [directory]
        sys.modules[namespace] = package
        return tuple(importlib.import_module(namespace+"."+name) for name in
                     ("reference_power_optimum", "hankel_pair_sum_checks"))
