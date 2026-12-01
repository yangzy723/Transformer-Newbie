"""生成第四课原生可编辑 PPT、矢量文字 PDF、逐页文字及预览。"""
import argparse
import json
import math
from pathlib import Path
import sys

from PIL import Image
from pptx import Presentation
from pptx.util import Inches
from pptx.oxml.xmlchemy import OxmlElement
from content import slides,SOURCES
from layout import ROOT,Canvas,header,save_vector_pdf,validate_layout
from ffn_pages import draw as draw_ffn
from concept_pages import draw as draw_concept
sys.path.insert(0,str(ROOT/'code'))
from lesson import build_report


def write_texts(items,canvases):
    body=['# 第四课：Transformer Block 与输出采样\n',
          f'{len(items)}页，60分钟。以下按页列出PPT中的正文与公式。\n']
    guide=['# 第四课逐页教案\n',f'{len(items)}页，约60分钟。\n',
           '| 时间 | 页码 | 讲授内容 |\n|---|---|---|']
    minute=0
    for item in items:
        end=minute+item['minutes']
        guide.append(f"| {minute}–{end} | {item['page']} | {item['title']} |")
        minute=end
    guide += ['\n数值与代码对应 assets/lesson_report.json 和 demo.ipynb；课堂操作及补充说明列在各页教案中。\n']
    for item,c in zip(items,canvases):
        i=item['page']
        excluded={item['title'],item['subtitle'],item['takeaway'],item['section'],f'{i:02d}/{len(items):02d}','Transformer Newbie'}
        visible=[m['text'] for m in c.text_metrics if not m['text'].startswith('TRANSFORMER  /') and m['text'] not in excluded]
        title=f"## {i:02d} · {item['title']}\n"
        body += ['\n'+title,item['subtitle']+'\n']+[t+'\n' for t in visible]
        formulas=getattr(c,'formula_expressions',[])
        body += ['$$\n'+expression+'\n$$\n' for expression in formulas]
        guide += ['\n'+title,'**讲解要点**：'+item['notes']+'\n','**结论**：'+item['takeaway']+'\n']
        item['visible_text']=visible;item['formulas']=formulas
    guide += ['\n## 参考文献与接口\n']
    for title,url in [
        ('Attention Is All You Need：多头注意力与逐位置 FFN',SOURCES['ffn']),
        ('On Layer Normalization in the Transformer Architecture','https://proceedings.mlr.press/v119/xiong20b.html'),
        ('Gaussian Error Linear Units','https://arxiv.org/html/1606.08415v5'),
        ('GLU Variants Improve Transformer',SOURCES['glu']),
        ('The Curious Case of Neural Text Degeneration：Top-p',SOURCES['sampling']),
        ('PyTorch LayerNorm',SOURCES['norm']),('PyTorch Linear',SOURCES['linear'])]:
        guide.append(f'- [{title}]({url})')
    for name,lines in [('slides.md',body),('teacher_guide.md',guide)]:
        (ROOT/name).write_text('\n'.join(lines),encoding='utf-8')
    (ROOT/'slides.json').write_text(json.dumps(items,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def write_code_map(items):
    import re
    notebook=json.loads((ROOT/'demo.ipynb').read_text())
    mapping={};heading='';pages=[];count=0
    for cell in notebook['cells']:
        source=cell['source']
        if isinstance(source,list):source=''.join(source)
        if cell['cell_type']=='markdown':
            match=re.search(r'^## (.+) · PPT ([0-9、]+)',source,re.M)
            heading=match.group(1) if match else ''
            pages=[int(n) for n in match.group(2).split('、')] if match else []
        elif cell['cell_type']=='code':
            count+=1
            for page in pages:mapping.setdefault(page,[]).append(f'代码单元 {count}：{heading}')
    rows=['# 第四课知识与代码对照\n',
          'Notebook 按课件顺序执行。矩阵使用行向量右乘，输出层与采样共享 logits=[2,1,0]。\n',
          '| 页码 | 知识 | Notebook |\n|---|---|---|']
    for item in items:
        lab='；'.join(mapping.get(item['page'],[])) or '结构概览；运算见对应模块页面'
        rows.append(f"| {item['page']} | {item['title']} | {lab} |")
    rows += ['\n完整精度数值见 [计算报告](assets/lesson_report.json)，核心函数见 [lesson.py](code/lesson.py)。',
             '\n`layer_norm` 对应归一化；`ffn_step` 对应升维、激活、下投影；`activation_derivative` 给出局部导数；',
             '`softmax`、`top_k`、`top_p`、`inverse_cdf` 与 `decode` 对应输出端计算。']
    (ROOT/'knowledge_code_map.md').write_text('\n'.join(rows)+'\n')


def build(only=None,preserve_notebook=False):
    items=slides()
    report=build_report(ROOT/'assets/lesson_report.json')
    ppt=Presentation();ppt.slide_width=Inches(13.333333);ppt.slide_height=Inches(7.5)
    ppt.core_properties.title='第四课：Transformer Block 与输出采样'
    ppt.core_properties.subject='Norm、多头注意力、FFN、激活函数、LM Head 与解码'
    ppt.core_properties.author='Transformer Newbie'
    ppt.core_properties.keywords='Transformer, FFN, GELU, SwiGLU, Sampling'
    canvases=[];rendered=[];thumbs=[]
    out=ROOT/'outputs/slide_previews';out.mkdir(parents=True,exist_ok=True)
    for item in items:
        if only and item['page'] not in only:continue
        slide=ppt.slides.add_slide(ppt.slide_layouts[6]);c=Canvas(slide)
        header(c,item,len(items))
        try:
            if draw_concept(c,item,report):
                pass
            elif draw_ffn(c,item,report):
                pass
            else:
                from output_pages import draw as draw_output
                assert draw_output(c,item,report),item['kind']
        except Exception:
            print(f"布局失败：第{item['page']}页 {item['title']}",flush=True)
            raise
        slide.notes_slide.notes_text_frame.text=(
            f"第{item['page']}页 · {item['section']}\n"+
            item['subtitle']+'\n\n'+item['notes']+'\n\n结论：'+item['takeaway']+
            '\n完整精度数值：assets/lesson_report.json。页面中的小数按显示位数取近似值。')
        transition=OxmlElement('p:transition');transition.set('spd','fast');transition.append(OxmlElement('p:fade'))
        slide._element.append(transition)
        c.image.save(out/f"slide_{item['page']:02d}.png")
        thumb=c.image.copy();thumb.thumbnail((628,354));thumbs.append(thumb)
        c.image=None;c.draw=None
        canvases.append(c);rendered.append(item)
        print(f"完成 {item['page']:02d}: {item['title']}",flush=True)
    validation=validate_layout(canvases)
    (out/'validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
    metrics=[dict(page=item['page'],title=item['title'],text=c.text_metrics,ink=c.ink_boxes)
             for item,c in zip(rendered,canvases)]
    (out/'layout_report.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n')
    suffix='_preview' if only else ''
    ppt.save(ROOT/f'class4_ffn_activation_sampling{suffix}.pptx')
    save_vector_pdf(canvases,ROOT/f'class4_ffn_activation_sampling{suffix}.pdf')
    sheet=Image.new('RGB',(1920,math.ceil(len(thumbs)/3)*374),'#DFE5EC')
    for i,thumb in enumerate(thumbs):sheet.paste(thumb,((i%3)*640+6,(i//3)*374+6))
    sheet.save(ROOT/'assets/slides_preview.jpg',quality=91)
    for start in range(0,len(thumbs),15):
        group=thumbs[start:start+15]
        contact=Image.new('RGB',(1920,math.ceil(len(group)/3)*374),'#DFE5EC')
        for j,thumb in enumerate(group):contact.paste(thumb,((j%3)*640+6,(j//3)*374+6))
        contact.save(out/f'contact_{start//15+1}.jpg',quality=92)
    if not only:
        write_texts(items,canvases)
        for kind,name in [('opening','opening'),('block','block'),('norm_purpose','norm'),('heads_purpose','multihead'),('expand','expand'),('project','ffn'),('nonlinearity','nonlinearity'),('activations','activations'),('residual','residual'),('softmax','softmax'),('selection','sampling'),('temperature','temperature'),('topp','top_p')]:
            import shutil
            page=next(item['page'] for item in items if item['kind']==kind)
            shutil.copyfile(out/f'slide_{page:02d}.png',ROOT/f'assets/preview_{name}.png')
        import hashlib
        for path in (ROOT/'assets/formulas').glob('*.png'):
            if not any(path.stem==hashlib.sha256((expr+str(size)).encode()).hexdigest()[:12] for c in canvases for expr,size in getattr(c,'formula_specs',[])):
                path.unlink()
        if not preserve_notebook:
            from build_notebook import build as build_nb
            build_nb(ROOT)
        write_code_map(items)
    print(f'生成完成：{len(rendered)}页；文字/公式重叠与边界检查通过。',flush=True)
    return validation


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages',help='仅渲染指定页，逗号分隔，用于版式检查')
    parser.add_argument('--slides-only',action='store_true',help='重建课件与文档，保留 Notebook')
    args=parser.parse_args()
    build(set(map(int,args.pages.split(','))) if args.pages else None,args.slides_only)
