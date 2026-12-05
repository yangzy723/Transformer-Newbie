"""构建第五课可编辑 PPT、PDF、Notebook、教案与逐页预览。"""
import argparse
import json
import math
import re
import runpy

from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from build_report import build as build_report
from content import SOURCES, slides
from layout import ROOT, Canvas, header, save_vector_pdf, validate_layout
from model_pages import draw as draw_model
from tensor_pages import draw as draw_tensor
from training_pages import draw as draw_training


def write_documents(items, canvases):
    transcript=["# 第五课：用 PyTorch 运行 Transformer\n",
                "28 页，60 分钟。正文来自 PPT 的同一排版源；数值来自实际训练和推理。\n"]
    guide=["# 第五课逐页教案\n",
           "28 页，60 分钟。配套 [Notebook](demo.ipynb) 与 [代码](code/model.py)。\n",
           "## 课前准备\n",
           "在课前安装依赖并顺序执行 Notebook；课堂使用 CPU。准备两个窗口：PPT 和 Notebook。"
           "开场加载 assets/tiny_transformer.pt，训练部分另建随机参数模型。"
           "Notebook 用 trained 表示随课模型，用 model 表示正在学习、训练的模型。\n",
           "## 时间安排\n",
           "| 时间（分钟） | PPT | 内容 |\n|---|---|---|"]
    minute=0
    for item in items:
        end=minute+item["minutes"]
        guide.append(f"| {minute}–{end} | {item['page']:02d} | {item['title']} |")
        minute=end
    assert minute==60
    for item,c in zip(items,canvases):
        excluded={item["title"],item["subtitle"],item["section"],"Transformer Newbie",
                  f"{item['page']:02d} / {len(items):02d}"}
        visible=[e["text"] for e in c.text_metrics
                 if e["text"] not in excluded and not e["text"].startswith("TRANSFORMER  /")]
        item["visible_text"]=visible
        item["formulas"]=getattr(c,"formulas",[])
        transcript += [f"\n## {item['page']:02d} · {item['title']}\n",item["subtitle"]+"\n"]
        transcript += [s+"\n" for s in visible]
        transcript += ["$$\n"+s+"\n$$\n" for s in item["formulas"]]
        guide += [f"\n## {item['page']:02d} · {item['title']}\n",
                  f"**时长：{item['minutes']} 分钟。** "+item["notes"]+"\n"]
    guide += ["\n## 课堂结果与讲解边界\n",
              "模型为 decoder-only 的 Pre-Norm 因果结构。ReLU FFN 与可学习位置表均为前课已讲结构；"
              "注意力由 nn.MultiheadAttention 完成，内部包含独立 Q/K/V 投影。"
              "固定小词表使用最长匹配编码，完整文本编码、模型计算与生成循环均实际执行。\n",
              "两句训练数据用于展示样本学习。训练数据上 loss 下降不表示已具备通用语言能力。"
              "生成实现完整前缀重算，未使用 KV Cache；输出长度受位置表与生成步数限制。\n",
              "PPT 中所有训练数值以 assets/lesson_report.json 为准。打印的 step loss 是对应更新前的损失；"
              "最终 loss 另做一次前向计算。不同 PyTorch 版本可能带来末位浮点差异。\n",
              "## 课后练习\n",
              "1. 打印 lm_head.weight 和其梯度的形状，解释为什么相同。\n"
              "2. 将生成函数的 argmax 替换为 torch.multinomial(probabilities, 1)，比较多次输出。\n"
              "3. 在 model.training_batch 中交换两句中的“茶”和“牛奶”，重新训练，比较相同提示词的续写。"
              "仅改变输入文字不会改变模型已学习的参数。\n",
              "## 参考接口\n"]
    guide += [f"- [{title}]({url})" for title,url in SOURCES]
    (ROOT/"teacher_guide.md").write_text("\n".join(guide).rstrip()+"\n")
    (ROOT/"slides.md").write_text("\n".join(transcript).rstrip()+"\n")
    (ROOT/"slides.json").write_text(json.dumps(items,ensure_ascii=False,indent=2)+"\n")


def write_map(items):
    import nbformat
    notebook=nbformat.read(ROOT/"demo.ipynb",as_version=4)
    mapping={};count=0;heading="";pages=[]
    for cell in notebook.cells:
        if cell.cell_type=="markdown":
            match=re.search(r"^## (.+) · PPT ([0-9、]+)",cell.source,re.M)
            heading=match.group(1) if match else ""
            pages=[int(p) for p in match.group(2).split("、")] if match else []
        elif cell.cell_type=="code":
            count+=1
            for p in pages:mapping[p]=f"单元 {count}：{heading}"
    lines=["# 第五课知识与代码对照\n",
           "14 个代码单元按授课顺序执行。模型定义在 code/model.py，FFN 算例在 code/examples.py。\n",
           "| PPT | 知识 | Notebook |\n|---|---|---|"]
    lines += [f"| {p['page']:02d} | {p['title']} | {mapping[p['page']]} |" for p in items]
    lines += ["\n## 独立程序\n",
              "- [model.py](code/model.py)：词表、编码、Block、完整模型、生成、保存与加载。",
              "- [examples.py](code/examples.py)：第四课 FFN、Parameter 与标量梯度。",
              "- [train.py](code/train.py)：完整 SGD 训练循环。",
              "- [infer.py](code/infer.py)：加载权重，打印逐步预测并生成。",
              "- [计算报告](assets/lesson_report.json)：PPT 中实际参数、损失、概率和生成过程。"]
    (ROOT/"knowledge_code_map.md").write_text("\n".join(lines)+"\n")


def build(slides_only=False):
    report=build_report()
    if not slides_only:
        from build_notebook import build as build_notebook
        build_notebook()
        execute=runpy.run_path(str(ROOT.parent/"class4/tools/execute_notebook.py"))["execute"]
        execute(ROOT/"demo.ipynb")
    items=slides()
    deck=Presentation()
    deck.slide_width=Inches(13.333333)
    deck.slide_height=Inches(7.5)
    deck.core_properties.title="第五课：用 PyTorch 运行 Transformer"
    deck.core_properties.subject="张量、模型参数、前向推理、自动求导、训练与自回归生成"
    deck.core_properties.author="Transformer Newbie"
    previews=ROOT/"outputs/slide_previews"
    previews.mkdir(parents=True,exist_ok=True)
    canvases=[];thumbs=[]
    for item in items:
        page=deck.slides.add_slide(deck.slide_layouts[6])
        canvas=Canvas(page)
        header(canvas,item,len(items))
        try:
            handled=draw_model(canvas,item,report) or draw_tensor(canvas,item,report) or draw_training(canvas,item,report)
            assert handled,item["kind"]
        except Exception:
            print(f"布局失败：{item['page']} {item['title']}",flush=True)
            raise
        page.notes_slide.notes_text_frame.text=(
            f"第五课 · 第{item['page']}页 · {item['minutes']}分钟\n\n"+item["notes"]+
            "\n\n配套：demo.ipynb，knowledge_code_map.md。"+
            "\n数值来源：assets/lesson_report.json。\n\n"+
            "\n".join(title+": "+url for title,url in SOURCES))
        canvas.image.save(previews/f"slide_{item['page']:02d}.png")
        thumbnail=canvas.image.copy()
        thumbnail.thumbnail((628,354))
        thumbs.append(thumbnail)
        canvas.image=None;canvas.draw=None
        canvases.append(canvas)
        print(f"完成 {item['page']:02d}：{item['title']}",flush=True)
    validation=validate_layout(canvases)
    (previews/"validation.json").write_text(json.dumps(validation,ensure_ascii=False,indent=2)+"\n")
    (previews/"layout_report.json").write_text(json.dumps(
        [dict(page=i["page"],text=c.text_metrics,ink=c.ink_boxes) for i,c in zip(items,canvases)],
        ensure_ascii=False,indent=2)+"\n")
    deck.save(ROOT/"class5_pytorch.pptx")
    save_vector_pdf(canvases,ROOT/"class5_pytorch.pdf")
    for start in range(0,len(thumbs),14):
        group=thumbs[start:start+14]
        sheet=Image.new("RGB",(1920,math.ceil(len(group)/3)*374),"#DFE5EC")
        for j,img in enumerate(group):sheet.paste(img,((j%3)*640+6,(j//3)*374+6))
        sheet.save(previews/f"contact_{start//14+1}.jpg",quality=92)
    sheet=Image.new("RGB",(1920,math.ceil(len(thumbs)/3)*374),"#DFE5EC")
    for j,img in enumerate(thumbs):sheet.paste(img,((j%3)*640+6,(j//3)*374+6))
    sheet.save(ROOT/"assets/slides_preview.jpg",quality=91)
    write_documents(items,canvases)
    write_map(items)
    print("生成完成：28页 / 60分钟，文字与公式重叠检查通过。")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slides-only",action="store_true",help="保留已执行 Notebook，只重建课件")
    build(parser.parse_args().slides_only)
