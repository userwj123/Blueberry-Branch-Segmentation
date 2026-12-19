"""Five video-grouped folds with one validation recording per fold."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

scripts = Path(__file__).resolve().parent
source = Path(os.environ['GREENHOUSE_ROOT']).resolve()
records = json.loads((source/'manifest_portable.json').read_text())
videos = ['20260902_170219', '20260902_132243_640480_yuan_1',
          '20260902_165226', '20260902_164853', '20260902_121826']
assert set(videos) == {r['video'] for r in records}
root = Path.cwd()
results = {}
for index, test in enumerate(videos):
    val = videos[(index+1) % len(videos)]
    rows = [dict(r, split='test' if r['video']==test else 'val' if r['video']==val else 'train')
            for r in records]
    assert len({r['pixel_sha256'] for r in rows}) == len(rows)
    if index == 0:
        assert rows == records
        folder = source/'s42'
    else:
        folder = root/f'fold{index}'
        folder.mkdir(exist_ok=True)
        if not (folder/'data').exists():
            (folder/'data').symlink_to(source/'data', target_is_directory=True)
        (folder/'manifest_portable.json').write_text(json.dumps(rows))
    counts = {s:sum(r['split']==s for r in rows) for s in ('train','val','test')}
    print('Fold',index,'test',test,'validation',val,counts,flush=True)
    if not (folder/'p2_test.json').exists():
        env = dict(os.environ, GREENHOUSE_ROOT=str(folder), TRIAL_SEED='42', TRIAL_EPOCHS='10')
        subprocess.run([sys.executable,'-u',scripts/'train_pair.py'],cwd=folder,env=env,check=True)
    fold = dict(counts=counts, validation=val)
    for model, filename in [('baseline','baseline_nms.json'),('p2','paired_nms.json')]:
        if not (folder/filename).exists():
            subprocess.run([sys.executable,'-u',scripts/'greenhouse_nms.py',folder,model],check=True)
        fold[model] = json.loads((folder/filename).read_text())
        assert fold[model]['box']['tp']+fold[model]['box']['fn']==sum(r['fruits'] for r in rows if r['split']=='test')
    fold['small_area_cut'] = json.loads((folder/'p2_test.json').read_text())['small_area_cut']
    results[test]=fold
    means = {}
    for model in ('baseline','p2'):
        for rule in ('box','mask'):
            means[model+'_'+rule]={m:statistics.mean(f[model][rule][m] for f in results.values())
                                    for m in ('precision','recall','small_recall','f1')}
    dest = root/'video_summary.json'
    dest.with_suffix('.tmp').write_text(json.dumps(dict(folds=results,macro=means),indent=2))
    dest.with_suffix('.tmp').replace(dest)
print('All five folds complete',flush=True)
