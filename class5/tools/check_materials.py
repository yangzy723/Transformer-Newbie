"""核对课件内容、边界、字体、Notebook与代码对应关系。"""
import json
from pathlib import Path
import re
import sys

import nbformat
from fontTools.ttLib import TTFont
from pptx import Presentation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from content import slides
from alignment import notebook_links, source_location
sys.path.insert(0,str(ROOT.parent/"class2/tools"))
from slide_design import course_fonts


def main():
    items=json.loads((ROOT/"slides.json").read_text())
    assert len(items)==len(slides())==40
    assert sum(i["minutes"] for i in items)==60
    deck=Presentation(ROOT/"class5_pytorch.pptx")
    assert len(deck.slides)==40
    assert abs(deck.slide_width/914400-13.333333)<1e-5
    regular,bold,_=course_fonts()
    available=TTFont(regular,fontNumber=0).getBestCmap()
    missing=set()
    metrics=json.loads((ROOT/"outputs/slide_previews/layout_report.json").read_text())
    cells_by_kind,cell_count=notebook_links()
    for item,page,metric in zip(items,deck.slides,metrics):
        assert len("".join(item["visible_text"]))>=90,item["page"]
        assert len(item["visible_text"])>=5,item["page"]
        assert len(page.notes_slide.notes_text_frame.text)>150
        assert item["notebook_cell"]==cells_by_kind[item["kind"]]
        assert item["source_line"]==source_location(item)[2]
        assert any(entry["text"].startswith(f"Notebook {item['notebook_cell']:02d}")
                   for entry in metric["text"]),item["page"]
        for shape in page.shapes:
            assert shape.left>=-10000 and shape.top>=-10000
            assert shape.left+shape.width<=deck.slide_width+20000,(item["page"],shape.name)
            assert shape.top+shape.height<=deck.slide_height+20000,(item["page"],shape.name)
            if shape.has_text_frame and shape.text.strip():
                assert shape.text_frame.auto_size.name=="NONE"
        for entry in metric["text"]:
            if not entry["mono"]:
                missing.update(ch for ch in entry["text"] if not ch.isspace() and ord(ch) not in available)
    assert not missing,missing
    validation=json.loads((ROOT/"outputs/slide_previews/validation.json").read_text())
    assert validation==dict(pages=40,text_formula_overlap=0,out_of_bounds=0)
    notebook=nbformat.read(ROOT/"demo.ipynb",as_version=4)
    nbformat.validate(notebook)
    code_cells=[c for c in notebook.cells if c.cell_type=="code"]
    assert len(code_cells)==cell_count==25
    assert all(c.execution_count is not None for c in code_cells)
    assert all(o.output_type!="error" for c in code_cells for o in c.outputs)
    for file in [*ROOT.glob("*.md"),ROOT.parent/"README.md"]:
        for target in re.findall(r"\]\(([^)]+)\)",file.read_text()):
            if "://" in target or target.startswith("#"):continue
            assert (file.parent/target.split("#")[0]).exists(),(file.name,target)
    mapping=(ROOT/"knowledge_code_map.md").read_text()
    for page in range(1,41):
        assert f"| {page:02d} |" in mapping
    assert (ROOT/"class5_pytorch.pdf").stat().st_size>100000
    assert (ROOT/"assets/tiny_transformer.pt").stat().st_size>10000
    print("PASS：40页 / 60分钟、原生形状边界、零文字/公式重叠、字体覆盖、讲者备注、")
    print("      每页Notebook与实际源码行号对应、25个已执行单元、PPT/PDF/权重、本地文档链接。")


if __name__=="__main__":main()
