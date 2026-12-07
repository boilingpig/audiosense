# -*- coding: utf-8 -*-
"""按模板生成《项目需求分析与概要设计文档》：在模板副本上填内容，保留原有版式。

用法：
    <python> _tools/build_doc1.py

处理原则：
  1. 模板原件只读，结果另存为新 docx；
  2. 保留模板的样式体系（Course Heading / Normal / 表格样式）与页眉页脚；
  3. 删除模板里给学生看的 Hint 提示段；
  4. 正文占位段按“内容条数”复用/增删，表格按内容行数增删（新增行复制上一行以保留格式）。
"""
import copy
import re
import sys
from pathlib import Path

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc1_content import CONTENT, COVER_LINES, RENAMES  # noqa: E402

TPL = Path(r"C:\Users\Administrator\Desktop\1. 项目需求分析与概要设计文档_模版.docx")
# 输出到项目自己的 docs 目录（项目已迁移到 D 盘）
OUT = Path(__file__).resolve().parents[1] / "docs" / \
    "1.项目需求分析与概要设计文档_环境音频智能情绪识别系统.docx"

HINT_STYLE = "Hint"
H3_STYLE = "Course Heading 3"


# ---------------------------------------------------------------- 基础工具
def iter_blocks(doc):
    """按文档真实顺序遍历段落与表格。"""
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc._body)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc._body)


def drop(element):
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def set_text(para, text):
    """替换段落文字，保留第一个 run 的字体格式。"""
    runs = para.runs
    if not runs:
        para.add_run(text)
        return
    runs[0].text = text
    for run in runs[1:]:
        drop(run._element)


def first_run_rpr(para):
    if para.runs:
        return para.runs[0]._element.find(qn("w:rPr"))
    return None


def set_multiline(para, lines):
    """替换段落文字并保留换行（封面用）。"""
    rpr = first_run_rpr(para)
    for run in list(para.runs):
        drop(run._element)
    for i, line in enumerate(lines):
        run = para.add_run()
        if i:
            run.add_break()
        run.add_text(line)
        if rpr is not None:
            run._element.insert(0, copy.deepcopy(rpr))


def new_paragraph_after(anchor_el, text, style_name, doc):
    """在指定元素（段落或表格）之后插入一个新段落，返回该段落。"""
    para = doc.add_paragraph(text)          # 先加到文末，再搬过去，避免父级问题
    try:
        para.style = doc.styles[style_name]
    except KeyError:
        para.style = doc.styles["Normal"]
    anchor_el.addnext(para._p)
    return para


def set_cell(cell, text):
    """填写单元格，保留模板单元格的字体格式。"""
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
    """复制最后一行来新增行，保留边框与字体格式。"""
    tr = copy.deepcopy(table.rows[-1]._tr)
    table._tbl.append(tr)
    return table.rows[-1]


def polish_table(table):
    """表格排版优化：行内不允许跨页断开；表头行在每页重复。"""
    for i, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.insert(0, cant_split)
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


# ---------------------------------------------------------------- 主流程
def main():
    if not TPL.exists():
        print(f"[错误] 找不到模板：{TPL}")
        return 1

    doc = docx.Document(str(TPL))

    # 1) 删除 Hint 提示段（模板给学生的填写说明）
    hints = 0
    for para in list(doc.paragraphs):
        if para.style is not None and para.style.name == HINT_STYLE:
            drop(para._p)
            hints += 1

    # 2) 按标题切分章节
    sections = {}
    current = None
    for block in iter_blocks(doc):
        if isinstance(block, Paragraph):
            style = block.style.name if block.style is not None else ""
            if style.startswith("Course Heading"):
                text = block.text.strip()
                m = re.match(r"^(\d+(?:\.\d+)*)", text)
                current = m.group(1) if m else text
                sections[current] = {"heading": block, "paras": [], "tables": [],
                                     "style": style}
                continue
            if current is not None:
                sections[current]["paras"].append(block)
        else:
            if current is not None:
                sections[current]["tables"].append(block)

    # 3) 重命名需要改的标题
    renamed = 0
    for key, title in RENAMES.items():
        sec = sections.get(key)
        if sec:
            set_text(sec["heading"], title)
            renamed += 1

    # 4) 填正文与表格
    filled_sections, filled_tables, missing = 0, 0, []
    for key, spec in CONTENT.items():
        sec = sections.get(key)
        if sec is None:
            missing.append(key)
            continue

        items = []
        for item in spec.get("paras", []):
            items.append(item if isinstance(item, tuple) else ("p", item))

        n_orig = len(sec["paras"])
        default_style = (sec["paras"][0].style.name
                         if n_orig and sec["paras"][0].style else "Normal")
        inserted = []

        for i, (kind, text) in enumerate(items):
            style_name = H3_STYLE if kind == "h3" else default_style
            if i < n_orig:
                para = sec["paras"][i]
                if kind == "h3":
                    try:
                        para.style = doc.styles[H3_STYLE]
                    except KeyError:
                        pass
                set_text(para, text)
                continue

            # 占位段不够用，需要新插入段落
            if inserted:
                anchor_el = inserted[-1]._p
            elif n_orig == 0:
                anchor_el = sec["heading"]._p        # 本节无占位段：插在标题后（表格前）
            elif sec["tables"]:
                anchor_el = sec["tables"][-1]._tbl   # 占位段已用完：多余内容放到表格后
            else:
                anchor_el = sec["paras"][-1]._p
            inserted.append(new_paragraph_after(anchor_el, text, style_name, doc))

        for para in sec["paras"][len(items):]:
            drop(para._p)

        for table, table_spec in zip(sec["tables"], spec.get("tables", [])):
            fill_table(table, table_spec)
            filled_tables += 1
        filled_sections += 1

    # 5) 封面
    cover_done = False
    for para in doc.paragraphs:
        if "项目名称" in para.text:
            set_multiline(para, COVER_LINES)
            cover_done = True
            break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))

    print(f"Hint 提示段已删除：{hints} 个")
    print(f"标题已改名：{renamed} 个")
    print(f"已填章节：{filled_sections} 个，已填表格：{filled_tables} 个")
    print(f"封面填写：{'完成' if cover_done else '未找到封面段落'}")
    if missing:
        print(f"[警告] 以下编号在模板中未找到：{missing}")
    left = sum(1 for p in docx.Document(str(OUT)).paragraphs
               if p.style is not None and p.style.name == HINT_STYLE)
    print(f"成品中残留 Hint 段：{left} 个")
    print(f"已保存：{OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
