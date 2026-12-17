import os, time, subprocess, sys, json
from pathlib import Path
import cv2, torch, numpy as np
import local_trial

root=Path.cwd()
for key in ['nnUNet_raw','nnUNet_preprocessed','nnUNet_results','TMPDIR','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH','XDG_CACHE_HOME']:
    folder=root/key
    folder.mkdir(exist_ok=True)
    os.environ[key]=str(folder)
os.environ.update(nnUNet_compile='false',nnUNet_n_proc_DA='2',OMP_NUM_THREADS='2')
name='Dataset916_BerryLocal'
raw=root/'nnUNet_raw'/name
for sub in ['imagesTr','labelsTr','validation']:
    (raw/sub).mkdir(parents=True,exist_ok=True)
split={'train':[],'val':[]}
for group,dataset in local_trial.prepare(True).items():
    for i,(x,_,y) in enumerate(dataset):
        if not (y==1).any(): continue
        key=f'{group}{i:04d}'
        split[group].append(key)
        assert cv2.imwrite(str(raw/'imagesTr'/f'{key}_0000.png'),x.permute(1,2,0).numpy()[:,:,::-1])
        if group=='val':
            assert cv2.imwrite(str(raw/'validation'/f'{key}_0000.png'),x.permute(1,2,0).numpy()[:,:,::-1])
        assert cv2.imwrite(str(raw/'labelsTr'/f'{key}.png'),np.where(y.numpy()==255,2,y.numpy()).astype('uint8'))
(raw/'dataset.json').write_text(json.dumps(dict(channel_names={'0':'R','1':'G','2':'B'},labels={'background':0,'branch':1,'ignore':2},numTraining=sum(map(len,split.values())),file_ending='.png',overwrite_image_reader_writer='NaturalImage2DIO')))
def run(command,*args):
    subprocess.run([str(Path(sys.executable).parent/command),*args],check=True)
run('nnUNetv2_plan_and_preprocess','-d','916','-c','2d','-np','2','-npfp','2')
(root/'nnUNet_preprocessed'/name/'splits_final.json').write_text(json.dumps([split]))
print('Prepared. Waiting for 12 GiB free on GPU 0-5.',flush=True)
for attempt in range(720):
    query='import torch; print(max([(torch.cuda.mem_get_info(i)[0],i) for i in range(min(6,torch.cuda.device_count()))]+[(0,-1)]))'
    import ast
    free,gpu=ast.literal_eval(subprocess.check_output([sys.executable,'-c',query],text=True))
    if free >= 12*1024**3: break
    time.sleep(60)
else: raise RuntimeError('GPU unavailable for 12 hours')
os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
args=['-tr','nnUNetTrainer_20epochs','-device','cuda']
run('nnUNetv2_train','916','2d','0',*args)
run('nnUNetv2_predict','-d','916','-c','2d','-f','0','-i',str(raw/'validation'),'-o','predictions','--save_probabilities','-npp','1','-nps','1',*args)
hits=np.zeros(4)
total=area=0
for key in split['val']:
    y=cv2.imread(str(raw/'labelsTr'/f'{key}.png'),0).ravel()==1
    score=np.load(f'predictions/{key}.npz')['probabilities'][1].ravel()
    assert score.size==y.size and np.isfinite(score).all()
    perm=np.random.default_rng(42+int(key[3:])).permutation(y.size)
    order=perm[np.argsort(-score[perm],kind='stable')]
    total+=y.sum()
    area+=(score>.5).mean()
    for j,k in enumerate([1,3,5,10]):
        hits[j]+=y[order[:round(k*y.size/100)]].sum()
Path('summary.json').write_text(json.dumps(dict(area=area/len(split['val']),recall= list(hits/total),budgets=[1,3,5,10])))
