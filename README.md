# Blueberry Branch Segmentation

Course research on locating annotated fruit-bearing branches under partial supervision. The study uses 550 greenhouse frames from five videos. Only branches with identifiable fruit connections were annotated. The 108 frames without confirmed branches contribute no branch supervision.

## Validation findings
At a fixed 5% image-area budget, the RGB model with an area penalty recovers 17.08% of marked branch pixels. The corresponding fruit-guided model recovers 22.87%. Adding skeleton recall gives 21.65%. These are pooled exploratory measurements on 95 annotated frames from one validation video. The other 31 frames have unknown branch labels. See [aggregate results](results/summary.json).

Predicting every pixel as branch yields 83.53% restricted Dice because the negative region contains only eroded fruit interiors. Use fixed-area recall and full-frame inspection alongside restricted scores. Full-image precision remains unknown.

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

See [ARIS workflow](aris/README.md). The manuscript is in progress.
