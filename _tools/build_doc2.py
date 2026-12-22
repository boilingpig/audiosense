# -*- coding: utf-8 -*-
"""按模板2生成《详细设计与实现文档》。

与文档1 的差别：
  * 模板2 的正文占位段用的是 CodeBlock（Consolas 等宽），直接填会像代码，
    所以普通段落强制使用 Normal，只有目录树/JSON/伪代码才用 code 项；
  * 支持插入图片（系统实现效果一章放实测图）。

用法： <python> _tools/build_doc2.py
"""
import copy
import re
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from docx.table import Table
from docx.text.paragraph import Paragraph

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc2_content import CONTENT, COVER_LINES, RENAMES  # noqa: E402

TPL = Path(r"C:\Users\Administrator\Desktop\2. 详细设计与实现文档_模版.docx")
OUT = Path(__file__).resolve().parents[1] / "docs" / \
    "2.详细设计与实现文档_环境音频智能情绪识别系统.docx"

HINT_STYLE = "Hint"
H3 = "Course Heading 3"


# ---------------------------------------------------------------- 基础工具
def iter_blocks(doc):
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc._body)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc._body)


def drop(el):
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def set_text(para, text, style_name=None):
    if style_name:
        try:
            para.style = para.part.document.styles[style_name]
        except Exception:
            pass
    runs = para.runs
    if not runs:
        para.add_run(text)
        return
    runs[0].text = text
    for run in runs[1:]:
        drop(run._element)


def clear_para(para):
    for run in list(para.runs):
        drop(run._element)


def set_multiline(para, lines):
    rpr = para.runs[0]._element.find(qn("w:rPr")) if para.runs else None
    for run in list(para.runs):
        drop(run._element)
    for i, line in enumerate(lines):
        run = para.add_run()
        if i:
            run.add_break()
        run.add_text(line)
        if rpr is not None:
            run._element.insert(0, copy.deepcopy(rpr))


def new_para_after(anchor_el, text, style_name, doc):
    para = doc.add_paragraph(text)
    try:
        para.style = doc.styles[style_name]
    except KeyError:
        para.style = doc.styles["Normal"]
    anchor_el.addnext(para._p)
    return para


def set_cell(cell, text):
    paras = cell.paragraphs
    first = paras[0]
    if first.runs:
        first.runs[0].text = text
        for run in first.runs[1:]:
            drop(run._element)
    else:
        first.add_run(text)
    for extra in paras[1:]:
        drop(extra._element)


def add_row_like(table):
    tr = copy.deepcopy(table.rows[-1]._tr)
    table._tbl.append(tr)
    return table.rows[-1]


def polish_table(table):
    for i, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.insert(0, OxmlElement("w:cantSplit"))
        if i == 0:
            tr_pr.insert(1, OxmlElement("w:tblHeader"))


def fill_table(table, spec):
    rows, header = spec["rows"], spec["header"]
    need = 1 + len(rows)
    while len(table.rows) > need:
        drop(table.rows[-1]._tr)
    while len(table.rows) < need:
        add_row_like(table)
    ncol = len(table.columns)
    for j, txt in enumerate(header[:ncol]):
        set_cell(table.rows[0].cells[j], txt)
    for i, row in enumerate(rows, start=1):
        for j, txt in enumerate(row[:ncol]):
            set_cell(table.rows[i].cells[j], txt)
    polish_table(table)
    return len(rows) + 1


def put_picture(para, path, width_in):
    clear_para(para)
    run = para.add_run()
    run.add_picture(str(path), width=Inches(width_in))
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER


# ---------------------------------------------------------------- 主流程
def main():
    if not TPL.exists():
        print(f"[错误] 找不到模板：{TPL}")
        return 1
    doc = docx.Document(str(TPL))

    hints = 0
    for para in list(doc.paragraphs):
        if para.style is not None and para.style.name == HINT_STYLE:
            drop(para._p)
            hints += 1

    sections, current = {}, None
    for block in iter_blocks(doc):
        if isinstance(block, Paragraph):
            style = block.style.name if block.style is not None else ""
            if style.startswith("Course Heading"):
                text = block.text.strip()
                m = re.match(r"^(\d+(?:\.\d+)*)", text)
                current = m.group(1) if m else text
                sections[current] = {"heading": block, "paras": [], "tables": []}
                continue
            if current is not None:
                sections[current]["paras"].append(block)
        else:
            if current is not None:
                sections[current]["tables"].append(block)

    renamed = 0
    for key, title in RENAMES.items():
        sec = sections.get(key)
        if sec:
            set_text(sec["heading"], title)
            renamed += 1

    filled, tables_done, missing = 0, 0, []
    for key, spec in CONTENT.items():
        sec = sections.get(key)
        if sec is None:
            missing.append(key)
            continue
        items = []
        for it in spec.get("paras", []):
            if isinstance(it, tuple):
                items.append(it)
            else:
                items.append(("p", it))

        n_orig = len(sec["paras"])
        inserted = []
        for i, item in enumerate(items):
            kind = item[0]
            if kind == "img":
                path, width = item[1], item[2]
                if i < n_orig:
                    para = sec["paras"][i]
                else:
                    anchor = (inserted[-1]._p if inserted else
                              (sec["tables"][-1]._tbl if sec["tables"] and n_orig == 0
                               else (sec["paras"][-1]._p if n_orig else sec["heading"]._p)))
                    para = new_para_after(anchor, "", "Normal", doc)
                    inserted.append(para)
                put_picture(para, path, width)
                continue

            text = item[1]
            style = {"code": "CodeBlock", "h3": H3}.get(kind, "Normal")
            if i < n_orig:
                para = sec["paras"][i]
                if kind == "h3":
                    try:
                        para.style = doc.styles[H3]
                    except KeyError:
                        pass
                set_text(para, text, style)
            else:
                if inserted:
                    anchor = inserted[-1]._p
                elif n_orig == 0:
                    anchor = sec["heading"]._p
                elif sec["tables"]:
                    anchor = sec["tables"][-1]._tbl
                else:
                    anchor = sec["paras"][-1]._p
                inserted.append(new_para_after(anchor, text, style, doc))

        for para in sec["paras"][len(items):]:
            drop(para._p)
        for table, tspec in zip(sec["tables"], spec.get("tables", [])):
            fill_table(table, tspec)
            tables_done += 1
        filled += 1

    cover_done = False
    for para in doc.paragraphs:
        if "项目名称" in para.text:
            set_multiline(para, COVER_LINES)
            cover_done = True
            break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"删除 Hint 段：{hints}")
    print(f"标题改名：{renamed}")
    print(f"已填章节：{filled}，已填表格：{tables_done}")
    print(f"封面：{'完成' if cover_done else '未找到'}")
    if missing:
        print(f"[警告] 未找到的章节键：{missing}")
    print(f"已保存：{OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
