#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PAPER_PYTHON=$1
"$PAPER_PYTHON" figures/fruit_results.py
"$PAPER_PYTHON" figures/p2_architecture.py
tectonic --keep-logs main.tex
cp main.pdf Blueberry_Branch_Segmentation_Course_Paper.pdf
