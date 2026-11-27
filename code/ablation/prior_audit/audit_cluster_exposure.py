import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(root/'code'))
from v65.replay import origins
from v6x.v6 import bucket

inventory = json.loads((out/'original_reference_inventory_144.json').read_bytes())
if inventory['verified_counts'] != {'A': 120, 'B': 24}:
    raise RuntimeError('Original reference verification incomplete')

settings = defaultdict(list)
for item in inventory['records']:
    record = json.loads(Path(item['original_result_path']).read_bytes())
    key = record['task']['dataset'], record['task']['horizon']
    settings[key].append(record['protocol'])

summaries, blocks = [], []
for (dataset, horizon), protocols in sorted(settings.items()):
    fields = ('seq_len', 'anchor', 'window', 'stride', 'refresh', 'test', 'channels')
    protocol = protocols[0]
    if any(any(p[field] != protocol[field] for field in fields) for p in protocols):
        raise ValueError(f'Inconsistent grouped geometry for {dataset}/{horizon}')
    test = origins(protocol, 'test')
    anchor, window, stride = (protocol[field] for field in ('anchor', 'window', 'stride'))
    now = bucket(test, anchor, protocol['refresh'])
    for variant, width in (('full', 24), ('full_horizon_wait', horizon)):
        observed = []
        for lo in range(0, horizon, width):
            stop = min(horizon, lo + width)
            last = now - stop
            low = np.maximum(protocol['seq_len'], last - window + 1)
            first = low + (anchor - low) % stride
            final = last - (last - anchor) % stride
            k = np.where(final >= first, (final-anchor)//stop-(first-anchor)//stop+1, 0)
            for idx in np.linspace(0, len(test) - 1, 13, dtype=int):
                keys = {(j-anchor)//stop for j in range(first[idx], last[idx]+1, stride)}
                if len(keys) != k[idx]:
                    raise ArithmeticError('Cluster count differs from explicit time keys')
            observed.append(k)
            blocks.append({'dataset': dataset, 'horizon': horizon, 'variant': variant,
                           'lead_first': lo, 'lead_stop_exclusive': stop, 'test_origins': len(test),
                           'k_min': int(k.min()), 'k_median': float(np.median(k)), 'k_max': int(k.max()),
                           'rank_deficient_ratio_k_lt_d': float(np.mean(k < 27)), 'k_le_2_ratio': float(np.mean(k <= 2))})
        values = np.concatenate(observed)
        summaries.append({'dataset': dataset, 'horizon': horizon, 'variant': variant, 'dimension': 27,
                          'channels': protocol['channels'], 'window': window, 'settings': len(protocols),
                          'block_origins': len(values), 'k_min': int(values.min()), 'k_median': float(np.median(values)),
                          'k_max': int(values.max()), 'rank_deficient_ratio_k_lt_d': float(np.mean(values < 27)),
                          'k_le_2_ratio': float(np.mean(values <= 2)),
                          'last_block_k': [int(k.min()), float(np.median(k)), int(k.max())]})

for name, rows in (('protocol_cluster_exposure', summaries), ('protocol_cluster_exposure_by_block', blocks)):
    with (out/f'{name}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
(out/'protocol_cluster_exposure.json').write_text(json.dumps({'scope': 'protocol only; no model forecasts or numerical covariance', 'rows': summaries}, indent=2) + '\n')
for row in summaries:
    if row['dataset'] == 'Electricity' and row['variant'] == 'full':
        print(row)

