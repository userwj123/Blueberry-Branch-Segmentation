# ARIS research and writing record

The project used the research and paper-writing instructions in [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) at upstream commit cc50a8d9471dc39dbda1c6487ffcb65deeda3e96. Codex executed the workflow steps and wrote the implementation. The training and evaluation scripts produced the experimental results.

| Stage | Activity and evidence |
| --- | --- |
| Experiment planning | The experiment-plan workflow defined the comparison and motivated grouping by video. See the [experiment plan](EXPERIMENT_PLAN.md). |
| Result analysis | The analyze-results workflow characterized the inflated restricted Dice and proposed area-conditioned comparisons. See the [baseline review](BASELINE_REVIEW.md). The executor implemented the area penalty. |
| Claim traceability | ARIS evidence_check.py was run on the [held-out claim set](heldout_claims.json). All 42 numeric strings occur in the stated source JSON. This is a deterministic presence check. |
| Paper preparation | The paper plan and the paper-writing, paper-write and paper-compile workflows informed the English manuscript, figure, tables and CVPR 2026 compilation. |
| Provisional manuscript review | A fresh same-family Codex reviewer checked the manuscript against result files and scoring code. Its feedback led to correcting a table reference, adding the existing skeleton-validation entries and clarifying the evaluation grid and architecture. This is a provisional same-family review. |

The experiment plan includes optional runs. The [results folder](../results/) contains the reported aggregates. No additional model runs were initiated during paper preparation.
