"""Render the validation retrieval curves from the recorded JSON results."""
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.pdfgen import canvas

here = Path(__file__).resolve().parent
results = here.parent.parent / "results"
baseline = json.loads((results / "summary.json").read_text())
unet = json.loads((results / "final/unet_01/validation.json").read_text())
budgets = (1, 3, 5, 10)
width, height = 244, 156
fig = canvas.Canvas(str(here / "validation_recall.pdf"), pagesize=(width, height))
ink = colors.HexColor("#243645")

def x(q):
    return 33 + 19.8 * q

def y(r):
    return 34 + 1.64 * r

fig.setFont("Helvetica", 8)
for r in (0, 10, 20, 30, 40, 50, 60):
    fig.setStrokeColor(colors.HexColor("#e2e7eb"))
    fig.line(x(0), y(r), x(10), y(r))
    fig.setFillColor(ink)
    fig.drawRightString(28, y(r) - 2.5, str(r))
for q in (0, *budgets):
    fig.drawCentredString(x(q), 23, str(q))
fig.drawCentredString(132, 10, "Image-area budget (%)")
fig.saveState()
fig.translate(10, 84)
fig.rotate(90)
fig.drawCentredString(0, 0, "Annotated-pixel recall (%)")
fig.restoreState()

def curve(values, color, legend, legend_y, dash=None):
    fig.setStrokeColor(colors.HexColor(color))
    fig.setFillColor(colors.HexColor(color))
    fig.setLineWidth(1.1)
    if dash:
        fig.setDash(dash)
    pts = [(x(q), y(100 * r)) for q, r in zip(budgets, values)]
    for a, b in zip(pts, pts[1:]):
        fig.line(*a, *b)
    if not dash:
        for a, b in pts:
            fig.circle(a, b, 1.7, stroke=0, fill=1)
    fig.line(42, legend_y + 2.5, 55, legend_y + 2.5)
    fig.setDash()
    fig.setFillColor(ink)
    fig.drawString(59, legend_y, legend)

curve([unet["guided_unet"]["annotated_recall_at_percent"][str(q)] for q in budgets], "#147d79", "Guided U-Net + area", 143)
curve([baseline["guided_area"][f"recall_top{q}"] for q in budgets], "#285c99", "Guided DeepLabV3 + area", 132)
curve([baseline["rgb"][f"recall_top{q}"] for q in budgets], "#9c5932", "Initial RGB DeepLabV3", 121)
curve([q / 100 for q in budgets], "#686f75", "Random expectation", 110, [3, 2])
fig.save()
