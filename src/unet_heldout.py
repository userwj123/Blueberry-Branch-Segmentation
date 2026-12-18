"""Evaluate frozen U-Net models under fixed thresholds and fixed area budgets."""
import json
from pathlib import Path

import numpy as np
import torch

import train_chain_low_memory as pipeline
from unet_control import SmallUNet

torch.set_num_threads(4)
dataset = pipeline.prepare()['test']
fruit = pipeline.model()
fruit.load_state_dict(torch.load('low_memory_01/runs/fruit/best.pt', weights_only=True))
fruit.eval()
results = {}
with torch.inference_mode():
    for name in ('rgb_unet', 'guided_unet'):
        model = SmallUNet().eval()
        model.load_state_dict(torch.load(Path('unet_01/runs') / name / 'best.pt', weights_only=True))
        hint = fruit if name.startswith('guided') else None
        total = predicted = pixels = tp = frames = 0
        hits = {5: 0, 10: 0}
        for index, (img, _, mask) in enumerate(dataset):
            truth = mask.numpy().ravel() == 1
            if not truth.any():
                continue
            score = model(pipeline.inputs(img[None], hint))['out'].softmax(1)[0, 1].numpy().ravel()
            assert np.isfinite(score).all()
            proposed = score > .5
            perm = np.random.default_rng(42 + index).permutation(score.size)
            order = perm[np.argsort(-score[perm], kind='stable')]
            total += truth.sum().item()
            predicted += proposed.sum().item()
            pixels += score.size
            tp += (proposed & truth).sum().item()
            frames += 1
            for budget in hits:
                hits[budget] += truth[order[:round(score.size * budget / 100)]].sum().item()
        assert frames == 134
        results[name] = dict(frames=frames, predicted_area=predicted/pixels,
                             polygon_dice=2*tp/(total+predicted),
                             recall_top5=hits[5]/total, recall_top10=hits[10]/total)
Path('unet_01/heldout.json').write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
