"""Start the search with a full set of existing eight-rail dot-product topologies."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"eight-rail-long-guides"))
from rows import length_and_routing_survey

cards = json.loads((HERE.parent/"eight-rail-energy-3h/materials/cards.json").read_text())
stamp = datetime.now(timezone.utc).isoformat()
results = []
for name in ("reference_low_loss_fig2_gvd","reference_moderate_loss_fig2_gvd","narrow_ridge_model"):
    for row in length_and_routing_survey(cards[name]):
        results.append(dict(material=name, **row))
(HERE/"initial-screen.json").write_text(json.dumps(dict(started_utc=stamp,
    finished_utc=datetime.now(timezone.utc).isoformat(), trials=results),separators=(',',':'))+'\n')
print(stamp, len(results), min(r['mean_weight_pump_fj_mac'] for r in results))
