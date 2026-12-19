# ARIS workflow record

The study used ARIS at commit [cc50a8d](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96) for experiment planning, result interpretation, evidence checking and manuscript preparation. Codex implemented the experiments and drafted the English LaTeX manuscript using that workflow. The reported values come from the archived evaluation outputs. A separate Codex session checked the initial branch and revised fruit analyses against the source results and evaluation code.

- [Branch evidence check](heldout_evidence.json) · 42 archived values
- [Fruit evidence check](fruit_evidence.json) · 26 archived values

The evidence checks verify value presence in source files. Model behavior is assessed by the reported experiments.

### Video rotation and training-only branch prior

The final analysis covers [five video splits](../results/fruit/video_folds.json), [late fusion](../results/fruit/fusion.json) and [paired area constraints](../results/adaptive_area.json). ARIS checked the presence of [20 fusion values](fusion_evidence.json) and [40 rotation and area-prior values](rotation_evidence.json). Across six runs the final checkpoints recorded 20 epochs each. Direct tensor comparisons found zero unequal model tensors within each fixed/adaptive seed pair. This null result is included in the paper. Qualitative panels in the course PDF are omitted from this public build.
