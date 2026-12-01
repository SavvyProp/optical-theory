"""Import the archived waveform engine while keeping the selected design's modules visible."""
import sys
from pathlib import Path

from training import STUDY
from guide_search import CARDS, save
from report import cost_per_read
from rows import mismatch
from system_run import Design, Simulation, propagate, run


# The historical engine prepends several campaign directories during import.
# Some of them contain a different replay.py or verify.py.
local = str(Path(__file__).resolve().parent)
if sys.path[0] != local:
    sys.path.insert(0, local)

__all__ = ["CARDS", "Design", "Simulation", "STUDY", "cost_per_read", "mismatch", "propagate", "run", "save"]
