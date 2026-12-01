"""Stop only this campaign's remaining numerical workers after its requested window."""
import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
UTC = datetime.timezone.utc
END = datetime.datetime.fromisoformat(json.loads((HERE.parent / "campaign.json").read_text())["deadline_utc"])
PROTECTED = {"deadline_snapshot.py", "run_digest.py", "shortlist.py", "system_front.py", "stress_summary.py",
             "plot_bias.py", "watch_comparison.py", "stop_after_deadline.py"}
SELF = os.getpid()


def numerical_workers():
    matches = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(proc.name)
            if pid == SELF or proc.stat().st_uid != os.getuid():
                continue
            argv = [os.fsdecode(v) for v in (proc / "cmdline").read_bytes().split(b"\x00") if v]
            if not argv or not Path(argv[0]).name.startswith("python"):
                continue
            script = next((s for s in argv[1:] if s.endswith(".py")), None)
            if script is None:
                continue
            path = Path(script)
            if not path.is_absolute():
                path = (proc / "cwd").resolve() / path
            path = path.resolve()
            if path.parent == HERE and path.name not in PROTECTED:
                matches.append((pid, path.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return matches


def main():
    if "--wait-until-deadline" in sys.argv:
        while time.time() < END.timestamp():
            time.sleep(min(20., max(0., END.timestamp() - time.time())))
    if datetime.datetime.now(UTC) < END:
        raise SystemExit("The live search is still inside its authorized window.")
    sent = []
    since = time.time()
    for _ in range(4):
        active = numerical_workers()
        if not active:
            break
        for pid, name in active:
            # Give the adaptive journal time to produce its gzip footer on normal exit.
            if name in {"semantic_adaptive.py", "semantic_followon.py"} and time.time() - since < 12:
                continue
            try:
                os.kill(pid, signal.SIGINT)
                sent.append({"script": name, "pid": pid})
            except ProcessLookupError:
                pass
        time.sleep(4)
    print(json.dumps({"closed": datetime.datetime.now(UTC).isoformat(), "signaled": sent,
                      "still_active": numerical_workers()}))


if __name__ == "__main__":
    main()
