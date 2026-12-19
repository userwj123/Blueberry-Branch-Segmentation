"""Build the fruit result table and figure from the archived aggregate counts."""
import json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

paper = Path(__file__).resolve().parents[1]
results = paper.parent / 'results/fruit'
read = lambda name: json.loads((results / (name + '.json')).read_text())
pair, nms, p2 = map(read, ('fruit_instance_comparison','mask_nms_summary','p2_comparison'))

def scores(d):
    t, u, v = (d[k] for k in ('tp','fp','fn'))
    return [t/(t+u), t/(t+v), 2*t/(2*t+u+v)]

rows = [('Public: 640', pair['640']['totals'][0]), ('Public: 960', pair['960']['totals'][0]),
        ('NMS: box', nms['box']), ('NMS: mask', nms['mask']),
        ('Greenhouse: baseline', p2['baseline']), ('Greenhouse: P2', p2['p2'])]
lines = [' & '.join([label, *(f'{100*s:.2f}' for s in scores(d)),str(d['tp']),str(d['fp'])]) + r' \\' for label,d in rows]
(paper/'sections/fruit_table.tex').write_text('\n'.join(lines)+r'\bottomrule'+'\n')

chart = canvas.Canvas(str(paper/'figures/p2_comparison.pdf'),pagesize=(244,146))
chart.setFont('Helvetica',8)
chart.setFillColor(HexColor('#334251'))
for y,label in zip((105,78,51),('Small-fruit recall','Overall recall','Precision')):
    chart.drawRightString(88,y+1,label)
for t in (0,20,40,60,80):
    x=94+t*1.55
    chart.setStrokeColor(HexColor('#e0e6eb'))
    chart.line(x,32,x,121)
    chart.drawCentredString(x,20,str(t))
chart.drawCentredString(157,7,'Percent')
for j,(key,color) in enumerate([('baseline','#547b9f'),('p2','#229575')]):
    d=p2[key]
    precision,recall,_=scores(d)
    chart.setFillColor(HexColor(color))
    chart.rect(97+68*j,130,8,7,stroke=0,fill=1)
    chart.drawString(108+68*j,130,{'baseline':'Baseline','p2':'P2'}[key])
    for y,r in zip((109,82,55),(d['small_hits']/d['small_gt'],recall,precision)):
        chart.rect(94,y-8*j,155*r,6,stroke=0,fill=1)
chart.save()
