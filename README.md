# Blueberry Branch Segmentation

Course research on locating annotated fruit-bearing branches under partial supervision. The study uses 550 greenhouse frames from five videos. Only branches with identifiable fruit connections were annotated. The 108 frames without confirmed branches contribute no branch supervision.

## Paper and results

[English course paper](paper/Blueberry_Branch_Segmentation_Course_Paper.pdf) formatted with the CVPR 2026 author kit. The [LaTeX source](paper/) builds with Tectonic or latexmk.

At a fixed 5% image-area budget on the held-out recording, matched DeepLabV3 partial RGB, full-background RGB, and partial RGB with the area penalty recover 7.47%, 14.17%, and 15.93% of marked pixels, respectively. Fruit guidance at width 384 gives 14.78%. Guided U-Net reaches 32.82% at the same budget and outputs an empty mask at threshold 0.5. These statistics cover 134 annotated frames from one held-out video.

Predicting every pixel as branch yields 83.53% restricted validation Dice because the only labeled negatives are eroded fruit interiors. Fixed-area recall measures how many marked pixels a candidate region recovers. Browse the [final aggregate results](results/final/) and [exploratory results](results/summary.json).

## Running the experiments
Use Python 3.12 on Linux and install requirements.txt. Supply your own data and a torchvision DeepLabV3 MobileNetV3 Large checkpoint. The private images, annotations and weights are excluded. Exact retraining requires access to the original data. A fresh checkout supports inspection of the aggregate results and ARIS records.

Place RGB images and matching YOLO polygon text files under data/images and data/labels. Class 0 denotes branch and class 1 fruit. Place manifest_portable.json at repository root as a JSON array with one record per frame, e.g.

```json
{"image":"images/example.jpg","label":"labels/example.txt","split":"train","video":"recording_a","pixel_sha256":"replace_with_decoded_rgb_hash","branches":2,"fruits":5}
```

Keep train, val and test videos disjoint. The study used 275/126/149 frames. From the repository root, with fresh output directories:

```bash
set -e
export BRANCH_DEVICE=cpu
export BRANCH_WEIGHTS=/absolute/path/to/deeplabv3_mobilenet_v3_large-fc3c493d.pth
for pair in low_memory_01/train_chain_low_memory area_01/area_trial local_01/local_trial; do
  folder=${pair%/*}
  mkdir "$folder"
  ln -s ../data ../manifest_portable.json "$folder/"
  (cd "$folder" && python -u "../src/${pair#*/}.py")
done
mkdir area_check_01
python src/check_area.py
```

The initial runs select by restricted validation Dice. Area and local trials retain epoch 20. The local trials add weak negatives at 4–12 pixels from annotated branches at width 384, scaled for training width. Evaluation uses 384 × 288. The optional nnU-Net control requires nnunetv2 2.6.2 and an NVIDIA GPU. Its setup is hardware-specific.

### Final comparisons

From the repository root, after the initial runs above:

```bash
for folder in full_01 native_01 unet_01 heldout_01; do
  mkdir "$folder"
  ln -s ../data ../manifest_portable.json "$folder/"
done
(cd full_01 && python -u ../src/full_control.py)
for seed in 42 43 44; do
  (cd native_01 && TRIAL_SEED="$seed" python -u ../src/native_trial.py)
done
(cd unet_01 && BRANCH_DEVICE=cpu python -u ../src/unet_control.py)
(cd heldout_01 && python -u ../src/heldout.py)
BRANCH_DEVICE=cpu python -u src/unet_heldout.py
```

The evaluation scripts require the corresponding trained checkpoints. The U-Net reference run uses CPU. Compile the paper from the paper directory with Tectonic or latexmk. The figure script rebuilds the vector plot from the aggregate JSON using ReportLab.

See the [ARIS workflow record](aris/README.md).

## Fruit instance segmentation extension

The revised paper adds public-set fruit checkpoint and mask suppression comparisons, and the five-epoch greenhouse P2 architecture comparison. See [fruit results](results/fruit/) and [fruit experiment instructions](src/fruit/README.md). The paper build chain is in [paper/build.sh](paper/build.sh).
