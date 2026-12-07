"""第五课原生可编辑版式：文字、矩阵、箭头、代码与透明公式。"""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
_original_path = list(sys.path)
sys.path.insert(0, str(ROOT.parent / "class3/tools"))
from presentation import Canvas, save_vector_pdf, validate_layout
from formulas import place_formula
sys.path[:] = _original_path

INK="172B42"; MUTED="536273"; BLUE="2458B8"; TEAL="087E83"
PALE="EDF3FB"; LINE="DDE4EB"; ORANGE="A15D26"; MINT="E8F4EF"; SAND="FFF2E5"


def text(c,x,y,w,s,size=20,color=INK,bold=False,center=False,h=None,mono=False):
    from PIL import ImageFont
    font=ImageFont.truetype(c.font_path,round(size*c.scale/72))
    lines=0
    for original in str(s).split("\n"):
        lines+=1;current=""
        for ch in original:
            if c.draw.textlength(current+ch,font=font)>w*c.scale-8:
                lines+=1;current=ch
            else:current+=ch
    height=h or lines*size/72*1.22+.04
    c.text(x,y,w,height,s,size,color,bold=bold,center=center,mono=mono)
    return y+height


def label(c,x,y,w,s,color=BLUE):
    return text(c,x,y,w,s,18,color,True)


def paragraph(c,x,y,w,s,size=20,color=INK):
    return text(c,x,y,w,s,size,color)


def box(c,x,y,w,h,title,body="",fill=PALE,color=BLUE,size=21):
    c.rect(x,y,w,h,fill,False)
    end=text(c,x+.18,y+.15,w-.36,title,size,color,True)
    if body:text(c,x+.18,end+.16,w-.36,body,19,INK)


def code(c,lines,x=.95,y=2.15,w=7.0,size=18,line_h=.34):
    import re
    lines=lines.splitlines() if isinstance(lines,str) else lines
    c.rect(x-.15,y-.13,w+.30,len(lines)*line_h+.26,"F3F6F9",False)
    for i,line in enumerate(lines):
        c.text(x,y+i*line_h,w,line_h+.04,line,size,INK,mono=not bool(re.search(r"[\u4e00-\u9fff]",line)))
    return y+len(lines)*line_h


def output(c,lines,x,y,w,size=18,line_h=.34):
    label(c,x,y-.45,w,"实际输出",TEAL)
    return code(c,lines,x,y,w,size,line_h)


def equation(c,expr,x,y,w,h=.65,size=28):
    c.formulas=getattr(c,"formulas",[])+[expr]
    path=ROOT/"assets/formulas"/(hashlib.sha256((expr+str(size)).encode()).hexdigest()[:12]+".png")
    place_formula(c,expr,path,x,y,w,h,font_size=size)


def table(c,headers,rows,x=.8,y=2.2,w=11.75,widths=None,row_h=.62,size=19):
    widths=widths or [1/len(headers)]*len(headers)
    xs=[x]
    for f in widths:xs.append(xs[-1]+w*f)
    c.rect(x,y,w,.48,PALE,False)
    for j,s in enumerate(headers):text(c,xs[j]+.12,y+.08,widths[j]*w-.24,s,17,BLUE,True)
    yy=y+.56
    for i,row in enumerate(rows):
        if i%2==0:c.rect(x,yy-.02,w,row_h-.02,"F7F9FB",False)
        for j,s in enumerate(row):text(c,xs[j]+.12,yy+.08,widths[j]*w-.24,s,size)
        yy+=row_h
    return yy


def arrow(c,x1,y1,x2,y2,color=BLUE):
    c.flow(x1,y1,x2,y2,color,width=2.8,head=.14)


def node(c,x,y,w,title,detail,fill=PALE,color=BLUE):
    c.rect(x,y,w,.95,fill,False)
    text(c,x+.10,y+.14,w-.20,title,22,color,True,True)
    text(c,x+.10,y+.57,w-.20,detail,16,MUTED,center=True)


def header(c,item,total):
    text(c,.75,.25,8,"TRANSFORMER  /  第五课",11.5,MUTED)
    text(c,10.2,.25,2.4,item["section"],11.5,TEAL,True)
    text(c,.73,.75,11.9,item["title"],31,INK,True)
    text(c,.75,1.43,11.85,item["subtitle"],18.5,MUTED)
    c.line(.75,6.91,12.58,6.91,LINE,width=.8)
    locator=f"Notebook {item['notebook_cell']:02d}  ·  {item['source_label']}"
    text(c,.75,7.06,10.6,locator,11,MUTED)
    text(c,11.75,7.06,.83,f"{item['page']:02d} / {total:02d}",11,MUTED,center=True)
