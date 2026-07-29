# verify evidence coverage
python -c "
import json, sys
conflicts = [json.loads(l) for l in open('data/raw/conflicts.jsonl')]
manifest  = [json.loads(l) for l in open('data/evidence/evidence_manifest.jsonl')]
manifest_ids = {r['case_id'] for r in manifest}
missing = [c['case_id'] for c in conflicts if c['case_id'] not in manifest_ids]
if missing:
    print(f'ERROR: {len(missing)} cases missing from evidence manifest')
    sys.exit(1)
print(f'OK: all {len(conflicts)} cases have evidence')
"