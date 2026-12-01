"""Create a file inventory for a finalized release, excluding self-referential hashes."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    paths=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['manifest.json','SHA256SUMS.txt'])
    entries=[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths]
    manifest={'study':'ETEW R2 final consistency revision','source_commit':'6e93b01e7e3f003e81a86fbcac810360dee7ebaf','observation_year':2018,'original_archived_computation_date':'2026-11-26','consistency_revision_date':'2026-11-27','interval_record_count':139968,'scope':'Reporting corrections and submission alignment using frozen R2 execution records.','files':entries}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=[e['sha256']+'  '+e['path'] for e in entries]
    lines.append(sha(ROOT/'manifest.json')+'  manifest.json')
    (ROOT/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n')
    print(f'{len(entries)} manifest entries; {len(lines)} SHA-256 checksums.')
if __name__=='__main__':main()
