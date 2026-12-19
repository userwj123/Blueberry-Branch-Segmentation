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

## Fruit instance segmentation revision

The chain for this revision was experiment evidence → paper plan → metric table and P2 figure from the archived counts → CVPR LaTeX draft → same-family source review and revisions → compilation and visual proof. The reviewer recomputed the fruit metrics and checked training, validation, and inference differences. Review remains provisional within the same model family. The greenhouse P2 counts were transcribed from the two server result files supplied in the chat.

To rebuild the revision with ReportLab and Tectonic installed, run **bash paper/build.sh python3**. The [fruit experiment instructions](../src/fruit/README.md) and [aggregate counts](../results/fruit/) accompany the paper.

## Qualitative figures and literature revision

The evidence and compile stages were repeated after adding a P2 feature-flow diagram and expanding related work with eight verified references. The course submission PDF was proofed with two optional qualitative panels from archived experiment exports. The public build includes the architecture, study-design and quantitative figures. Qualitative images are supplied separately for the course build. Their filenames and inputs are defined in paper/figures/qualitative.py.

## Submission checks

The course PDF was checked for its author and title, seven pages, six figures, four tables, fifteen numbered references and key outcomes. The ARIS checker verified the presence of all 26 numeric entries in the [fruit claim manifest](fruit_claims.json) against the archived [source results](../results/fruit/). The [checker output](fruit_evidence.json) records this deterministic check. The PDF with both photo panels is supplied through the course upload.
