"""Draw the P2 fusion and prediction paths from the implemented model configuration."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

out = Path(__file__).resolve().with_name("p2_architecture.pdf")
c = canvas.Canvas(str(out), pagesize=(250, 119))
ink, added = HexColor("#233F54"), HexColor("#51877F")

def node(x, y, w, label, highlight=False):
    c.setFillColor(HexColor("#E9F3F0" if highlight else "#EAF1F8"))
    c.setStrokeColor(added if highlight else HexColor("#a5b5c4"))
    c.roundRect(x, y, w, 18, 3, stroke=1, fill=1)
    c.setFillColor(ink)
    c.setFont("Helvetica", 8)
    c.drawCentredString(x+w/2, y+6, label)

def link(points, highlight=False):
    color = added if highlight else HexColor("#6d879b")
    c.setStrokeColor(color)
    c.setFillColor(color)
    for a, b in zip(points, points[1:]):
        c.line(*a, *b)
    (u,v),(x,y) = points[-2:]
    dx,dy = x-u,y-v
    norm = (dx*dx+dy*dy)**.5
    dx,dy = dx/norm,dy/norm
    p = c.beginPath()
    p.moveTo(x,y); p.lineTo(x-4*dx+2*dy,y-4*dy-2*dx)
    p.lineTo(x-4*dx-2*dy,y-4*dy+2*dx); p.close()
    c.drawPath(p, fill=1, stroke=0)

node(4,92,78,"Backbone stride 4",True)
node(4,60,78,"Neck P3 (stride 8)")
node(4,11,78,"Neck P4 / P5")
node(105,92,66,"Concat + C3k2",True)
node(187,92,59,"P2 (stride 4)",True)
node(163,36,83,"Instance head")
link([(82,101),(105,101)],True)
link([(67,78),(67,85),(136,85),(136,92)],True)
c.setFont("Helvetica",7); c.setFillColor(added); c.drawString(91,74.5,"2× upsample")
link([(171,101),(187,101)],True)
link([(216,92),(216,54)],True)
link([(82,69),(151,69),(151,45),(163,45)])
link([(82,20),(150,20),(150,41),(163,41)])
c.setFont("Helvetica",7); c.setFillColor(added); c.drawString(4,2,"Green lines and nodes indicate the added path.")
c.save()
