"""Refresh independent evidence through the common end time without modifying accepted rows."""
import datetime,json,time
from comparison import build
from tile_packet import HERE

end=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
while True:
    try:build()
    except json.JSONDecodeError:pass # concurrent in-progress last journal write
    if time.time()>=end:break
    time.sleep(min(59.,max(.01,end-time.time())))
