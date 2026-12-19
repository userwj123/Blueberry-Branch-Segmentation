# Fruit experimental inputs

| Experiment | Inputs | Code |
| --- | --- | --- |
| Public checkpoint comparison | 100 BSAIL test images, single-class YOLO polygons, paired 640 and 960 checkpoints | evaluate.py |
| Shared-candidate suppression | Same test inputs and 960 checkpoint | mask_nms_trial.py |
| Greenhouse P2 comparison | 550 images and labels, grouped split manifest with image size, and 640 initialization checkpoint | train_pair.py and p2_validation.py |

The public tests use relative image and label paths from records.json. Checkpoint identifiers are in the [evaluation archive](../../results/fruit/fruit_instance_comparison.json). P2 uses the same greenhouse split as the branch study, and the validation patch aligns the P2 output grid to the target mask grid. The original data and checkpoints are required to rerun the published scores.

The training input directory GREENHOUSE_ROOT contains manifest_portable.json and data/. FRUIT_CHECKPOINT_DIR contains 640.pt. The manifest records image and label paths relative to data/, size as [width, height], split and fruit count (fruits). The output directory shares a filesystem with the source frames for hard linking. Validation uses the P2 grid adapter only for the four-level model.

### Extended experiment protocol

The follow-up protocol in run_extended.sh uses a fresh working directory and absolute GREENHOUSE_ROOT and FRUIT_CHECKPOINT_DIR paths. It pairs baseline and P2 models for ten epochs at seeds 42, 43 and 44. The five-epoch comparison in the course paper remains separate.

After box suppression at IoU 0.70, the score filter uses predicted mask area to split candidates at 92 pixels on the 640 grid. Validation selects either one global confidence cutoff or two size-specific cutoffs from {0.15, 0.25, 0.35, 0.45, 0.55, 0.65}. Both policies maximize validation F1 subject to matching at least as many small fruits as the fixed 0.25 rule. Ties favor precision and then the smaller gap between cutoffs. A separate P2 comparison uses shared raw candidates and fixed 0.25 confidence for box and mask suppression. The existing greenhouse test video has been inspected previously, making these analyses exploratory.

### Video rotation and late fusion

video_folds.py uses the original s42 checkpoints under GREENHOUSE_ROOT and trains paired models in fold1 through fold4 in the working directory. The cycle rotates the test and validation assignments. The same recordings are reused across analyses. Results are exploratory.

fusion.py uses those five pairs and independently selects a validation F1 threshold for each method. Each method has the same nine-point grid and ties favor precision. The scale weight uses predicted mask area and the training-fold lower quartile. Equal fusion and area-weighted fusion use the same mask matching and final mask suppression. The agreement variant also weights paired scores by (1 + mask IoU)/2. The time fields record baseline inference, P2 inference and the combined candidate processing for all fusion variants after the first frame.
