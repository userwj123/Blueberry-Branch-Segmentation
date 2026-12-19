"""Summarize complete seed pairs, retaining individual seed results."""
from pathlib import Path
from statistics import mean, stdev
import json
import sys

root = Path(sys.argv[1])
metrics = ['precision', 'recall', 'small_recall', 'f1']
pairs = {}
for seed in [42, 43, 44]:
    folder = root / f's{seed}'
    files = {model: folder / f'{model}_policy.json' for model in ['baseline', 'p2']}
    if not all(path.exists() for path in files.values()):
        continue
    pairs[seed] = {}
    for model, path in files.items():
        trial = json.loads(path.read_text())
        reference = json.loads((folder / f'{model}_test.json').read_text())
        fixed = trial['test']['fixed']
        assert fixed['small_gt'] == reference['small_gt'] == 914
        assert fixed['tp'] + fixed['fn'] == reference['tp'] + reference['fn'] == 1587
        # Decoding at a lower initial confidence may affect a tied candidate.
        # Keep the native fixed-threshold run available as a separate control.
        trial['test']['native_counts'] = reference
        pairs[seed][model] = trial['test']
    nms_file = folder/'paired_nms.json'
    if nms_file.exists():
        pairs[seed]['nms'] = json.loads(nms_file.read_text())
if not pairs:
    raise SystemExit('No complete seed pairs')
aggregate = {}
for model in ['baseline', 'p2']:
    for policy in ['fixed', 'global_best', 'size_aware']:
        key = model + '_' + policy
        aggregate[key] = {}
        for metric in metrics:
            values = [pair[model][policy][metric] for pair in pairs.values()]
            aggregate[key][metric] = {'mean': mean(values), 'sample_sd': stdev(values) if len(values)>1 else None}
print(json.dumps({'paired_seeds':pairs,'aggregate':aggregate},indent=2))
