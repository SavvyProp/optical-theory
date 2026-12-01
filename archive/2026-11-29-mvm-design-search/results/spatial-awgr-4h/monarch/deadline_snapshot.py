"""Publish the final common-deadline shortlist using only in-window evidence."""
import time

from shortlist import build_short
from comparison import EVALUATION_CUTOFF
from stress_summary import main as summarize_stress
from system_front import main as price_bias
from run_digest import main as count_work


def main():
    remaining = EVALUATION_CUTOFF.timestamp() - time.time()
    while remaining > 0:
        time.sleep(min(30, remaining))
        remaining = EVALUATION_CUTOFF.timestamp() - time.time()
    # An incomplete final write can only overlap for one or two filesystem operations.
    for attempt in range(5):
        try:
            build_short()
            price_bias()
            summarize_stress()
            count_work()
            break
        except (ValueError, FileNotFoundError):
            if attempt == 4:
                raise
            time.sleep(.25)
    from plot_bias import main as plot
    plot()


if __name__ == "__main__":
    main()
