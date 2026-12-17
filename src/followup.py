"""Select a topology weight on validation data, then evaluate the selected run."""
import json
import os
import time
from pathlib import Path

source = Path('../low_memory_01').resolve()
while not (source / 'runs/exit_code').exists():
    time.sleep(30)
if (source / 'runs/exit_code').read_text().strip() != '0':
    raise RuntimeError('Initial training failed. Inspect low_memory_01/chain.log.')
if not (source / 'runs/comparison.json').exists():
    raise RuntimeError('Initial comparison artifact is missing.')

import torch
import train_chain_low_memory as training

torch.set_num_threads(4)
data = training.prepare()
fruit = training.model()
fruit.load_state_dict(torch.load(source/'runs/fruit/best.pt', map_location='cpu', weights_only=True))
fruit.eval()
original_loss = training.topology_loss
candidates = []
for weight in (0.10, 0.50):
    # The shared training loop multiplies the structure term by 0.25.
    def scaled_loss(*args, **kwargs):
        return original_loss(*args, **kwargs) * (weight / 0.25)
    training.topology_loss = scaled_loss
    name = f'guided_structure_{weight:.2f}'
    model = training.train(name, data, 20, fruit_model=fruit, topology=True)
    validation = training.evaluate(model, data['val'], fruit, 2)
    candidates.append((validation['dice'], weight, name, validation))

name = 'fruit_guided_topology'
rows = (source/'runs'/name/'epochs.jsonl').read_text().splitlines()
validation = max((json.loads(row)['validation'] for row in rows), key=lambda m: m['dice'])
candidates.append((validation['dice'], 0.25, name, validation))
_, weight, name, validation = max(candidates, key=lambda item: item[0])
folder = source/'runs' if weight == 0.25 else Path('runs')
model = training.model()
model.load_state_dict(torch.load(folder/name/'best.pt', map_location='cpu', weights_only=True))
result = dict(selected_weight=weight, validation_candidates=[
    dict(weight=w, validation=m) for _, w, _, m in candidates],
    test=training.evaluate(model, data['test'], fruit, 2),
    scope='Confirmed branch and fruit-interior pixels only')
Path('runs/tuning_summary.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
