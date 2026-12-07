"""页码、Notebook 单元和真实源码行号的对应关系。"""
import ast
from pathlib import Path

import nbformat

ROOT=Path(__file__).resolve().parents[1]


def notebook_links():
    book=nbformat.read(ROOT/"demo.ipynb",as_version=4)
    result={};count=0
    for cell in book.cells:
        if cell.cell_type!="code":
            continue
        count+=1
        for kind in cell.metadata.get("lesson_kinds",[]):
            assert kind not in result,kind
            result[kind]=count
    return result,count


def source_location(item):
    filename,qualified=item["source"]
    node=ast.parse((ROOT/filename).read_text())
    for name in qualified.split("."):
        node=next(n for n in node.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
    return filename,qualified,node.lineno


def attach_alignment(items):
    cells,count=notebook_links()
    for item in items:
        item["notebook_cell"]=cells[item["kind"]]
        filename,qualified,line=source_location(item)
        item["source_line"]=line
        item["source_label"]=f"{Path(filename).name}:{line} · {qualified}"
    return count
