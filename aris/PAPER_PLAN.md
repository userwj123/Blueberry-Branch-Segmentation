# Evaluating Fruit-Bearing Branch Segmentation under Partial Annotation
Working outline, 17 December 2026. Codex applied ARIS paper-plan to the initial results. Independent review pending.

## Abstract draft
Selective harvesting requires identifying branches associated with visible fruit. In our annotations, ambiguous connections are omitted. We investigate how this choice affects supervision and evaluation on 550 greenhouse frames from five videos. With evaluation restricted to annotated branch and fruit-interior pixels, predicting every pixel as branch already achieves 83.53% validation Dice. We therefore measure the fraction of annotated branch pixels recovered within a fixed image area. At a 5% budget, a fruit-guided model trained with an area penalty recovers 22.87% of annotated branch pixels, compared with 17.08% for its RGB counterpart. These exploratory results motivate a controlled study of local weak negatives and training resolution.

## 1. Introduction
A visible berry may lie beside several intersecting branches. When occlusion obscures their connection, the annotator can mark the berry while leaving its supporting branch unresolved. A model can exploit this annotation pattern by labeling almost everything outside fruit interiors as branch. We quantify this failure and examine how spatial constraints change the ranking of branch pixels.

## 2. Related work
Review partial supervision, thin-structure segmentation and plant perception. Verify references before drafting.

## 3. Methods
Fruit guidance multiplies each RGB channel by one plus the frozen fruit probability. The area term penalizes mean predicted branch probability above 0.03 on annotated frames with coefficient 8. Local weak negatives occupy a training-only ring at distances 4–12 pixels at width 384, scaled with training width. Other unknown pixels retain the ignore label. The ring may cross unannotated branches.

## 4. Evaluation
Three videos train, one validates, one is held out. Use 95 branch-annotated validation frames for pixel recall, report prediction area separately on 31 unresolved frames. Fix evaluation at 384 by 288. Compare 1%, 3%, 5% and 10% budgets. Use matched epoch-20 checkpoints for the area and local comparisons. Earlier unrestricted runs selected by partial Dice require separate reporting. Treat nnU-Net as an exploratory reference with a different training budget. Previous test inspection limits confirmatory claims.

## 5. Discussion
Show failure cases and full-frame overlays. Report single-seed and single-video uncertainty. Foreground retrieval cannot establish full-image precision, fruit-to-branch association accuracy or robot performance.
