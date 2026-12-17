# ARIS analyze-results | Retrospective analysis
Codex followed the installed analyze-results/SKILL.md in this session. The area penalty and sweep were designed before this review. No independent reviewer was invoked.
Source archive SHA256 d0ae673d32b528268612a949543beb40fe3167a139e32901ade70a6ea78b656b

| Model | Partial test Dice (%) | Validation predicted area (%) | Validation recall within top 5% (%) |
|---|---:|---:|---:|
| rgb | 89.618 | 89.752 | 10.101 |
| rgb_topology | 89.594 | 92.292 | 12.380 |
| fruit_guided | 89.937 | 96.172 | 6.301 |
| fruit_guided_topology | 90.231 | 95.483 | 6.327 |

Partial test Dice difference, combined minus RGB: +0.613 percentage points. Validation sweep range: 0.059 points. Selected weight: 0.25.
All-positive validation partial Dice: 83.53%. The evaluated pixels cover 1.08% of the 95 branch-positive validation images.
Single seed, one validation video. These scores do not establish full-image segmentation quality. Guidance uses RGB intensity modulation, not an additional input channel. No evidence yet that fruit guidance improves branch localization at fixed area.
Next decision: compare the area-penalty runs against matched controls at 1/3/5/10 percent prediction budgets on validation, inspect full-image overlays and check for collapse. Keep test evaluation separate.