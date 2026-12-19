"""Compose submission-only panels from archived predictions and annotations."""
from pathlib import Path
import argparse
from PIL import Image, ImageDraw, ImageFont

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("fruit_examples",type=Path)
p.add_argument("branch_examples",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()
args.output.mkdir(exist_ok=True,parents=True)
font=ImageFont.load_default(size=29)
small=ImageFont.load_default(size=25)
ink="#25394b"

def grid(rows, headings, row_labels, name, panel_width, panel_height):
    gap=12
    width=len(headings)*(panel_width+gap)-gap
    height=45+len(rows)*(panel_height+48)
    page=Image.new("RGB",(width,height),"white")
    d=ImageDraw.Draw(page)
    for j,h in enumerate(headings):
        d.text((j*(panel_width+gap)+panel_width//2,18),h,font=font,fill=ink,anchor="mm")
    for i,row in enumerate(rows):
        top=45+i*(panel_height+48)
        d.text((4,top+3),row_labels[i],font=small,fill=ink)
        for j,img in enumerate(row):
            img.thumbnail((panel_width,panel_height),Image.Resampling.LANCZOS)
            x=j*(panel_width+gap)+(panel_width-img.width)//2
            y=top+37+(panel_height-img.height)//2
            page.paste(img,(x,y))
    page.save(args.output/name,quality=94,subsampling=0)

fruit=[]
for i in (1,2):
    row=[]
    for tag in ("ground_truth","old640_at640","new960_at960"):
        with Image.open(args.fruit_examples/f"{i}_{tag}.jpg") as im:
            # Remove the original export's text banner. Keep the same viewport in all three columns.
            box=(0,25,im.width,im.height)
            if i==1:
                # Same upper cluster crop in all configurations.
                box=(0,25,im.width,25+round(im.width*0.74))
            row.append(im.convert("RGB").crop(box))
    fruit.append(row)
grid(fruit, ["Manual masks","640 configuration","960 configuration"],
     ["(a) Median-count frame, upper cluster crop","(b) Maximum-count frame, full view"],
     "fruit_examples.jpg",480,365)

branch=[]
for key in ("t00113","t00192"):
    path=next(args.branch_examples.glob(f"*{key}.jpg"))
    with Image.open(path) as im:
        w=im.width//4
        assert im.width==4*w
        branch.append([im.convert("RGB").crop((j*w,0,(j+1)*w,im.height)) for j in range(4)])
grid(branch, ["RGB frame","Branch annotation","Prediction at 0.50","Top 5% of scores"],
     ["(a) Upright stem among intersecting leaves","(b) Thin branch under dense foliage"],
     "branch_examples.jpg",384,288)
