import hashlib
import json
import sys
from pathlib import Path

root, out = map(Path, sys.argv[1:])
patterns = {'A': root/'TrackA'/'tasks', 'B': root/'TrackB'/'tasks'}
official = root/'official'/'TrackB'/'tasks'
records = {}
for track, parent in patterns.items():
    for result in parent.glob('*/RESULT.json'):
        settings = json.loads(result.read_bytes())['task']
        if settings['horizon'] in (336, 720):
            records[settings['task_id']] = track, result
for result in official.glob('*/RESULT.json'):
    settings = json.loads(result.read_bytes())['task']
    if settings['dataset'] == 'Electricity' and settings['horizon'] in (336, 720):
        records[settings['task_id']] = 'B', result

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

verified = []
issues = []
for name, (track, result) in sorted(records.items()):
    try:
        receipt = json.loads(result.with_name('COMPLETED.json').read_bytes())
        if receipt['task_id'] != name:
            raise ValueError('receipt task name differs')
        for filename in ('RESULT.json', 'per_origin.npz'):
            if receipt['sha256'][filename] != sha(result.with_name(filename)):
                raise ValueError(f'hash mismatch: {filename}')
        verified.append({'track': track, 'task_id': name, 'original_result_path': str(result), 'sha256': receipt['sha256']})
    except (OSError, KeyError, ValueError) as error:
        issues.append({'task_id': name, 'detail': str(error)})
counts = {t: sum(r['track'] == t for r in verified) for t in ('A', 'B')}
output = {'verified_counts': counts, 'official_grouped_override': str(official), 'issues': issues, 'records': verified}
(out/'original_reference_inventory_144.json').write_text(json.dumps(output, indent=2) + '\n')
print(counts, 'issues', len(issues))

