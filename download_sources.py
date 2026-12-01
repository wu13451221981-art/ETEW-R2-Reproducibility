import concurrent.futures
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote

root=Path(__file__).resolve().parent
tree=json.loads((root/'source_tree.json').read_text())
paths=[
    'Data Files/BuildingLoad/EastCampus.csv',
    'Data Files/BuildingLoad/GeiselLibrary.csv',
    'Data Files/PVGenerator/HopkinsParkingPV.csv',
    'Data Files/Trade Street Off-campus Microgrid/TradeStreetPV.csv',
]
dest=root/'raw_sources'
dest.mkdir(exist_ok=True)
def fetch(path):
    url='https://raw.githubusercontent.com/sushilsilwal3/UCSD-Microgrid-Database/'+tree['sha']+'/'+quote(path)
    data=urlopen(url,timeout=40).read()
    target=dest/Path(path).name
    target.write_bytes(data)
    return {'file':target.name,'path':path,'url':url,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    records=list(pool.map(fetch,paths))
(root/'source_manifest.json').write_text(json.dumps({'repository_commit':tree['sha'],'files':records},indent=2))
for r in records: print(r)
