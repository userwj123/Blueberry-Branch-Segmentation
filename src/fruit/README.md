# Fruit experimental inputs

| Experiment | Inputs | Code |
| --- | --- | --- |
| Public checkpoint comparison | 100 BSAIL test images, single-class YOLO polygons, paired 640 and 960 checkpoints | evaluate.py |
| Shared-candidate suppression | Same test inputs and 960 checkpoint | mask_nms_trial.py |
| Greenhouse P2 comparison | 550 images and labels, grouped split manifest with image size, and 640 initialization checkpoint | train_pair.py and retry_patch.py |

The public tests use relative image and label paths from records.json. Checkpoint identifiers are in the [evaluation archive](../../results/fruit/fruit_instance_comparison.json). P2 uses the same greenhouse split as the branch study, and the validation patch aligns the P2 output grid to the target mask grid. The original data and checkpoints are required to rerun the published scores.
