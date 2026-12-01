"""Price one issued pair with both physically separate RF banks in each copy."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pricing_bridge import reprice_document


def reconcile(raw,pricing=None):
    if raw.get("status")=="ok" and raw.get("serial_pump") and "pair" not in raw:
        # Each of the two resident OPA packets sees half the global reads.
        reads=raw["stages"][0]["ledger"]["amplifier_reads"]
        raw=dict(raw,settings=dict(raw["settings"],amplifier_reads=reads))
    return reprice_document(raw,pricing)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        p=Path(arg)
        doc=json.loads(p.read_text())
        p.write_text(json.dumps(reconcile(doc),indent=1,allow_nan=False)+"\n")
