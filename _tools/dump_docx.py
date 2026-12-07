"""临时工具：把 docx 的结构（标题层级、正文、表格）导出成文本，用于对齐模板。

用法：
    <python> _tools/dump_docx.py <docx路径> [<docx路径> ...]
"""
import sys
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph


def iter_block_items(parent):
    """按文档真实顺序遍历段落和表格。"""
    from docx.oxml.ns import qn

    body = parent.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)
        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


def dump(path: Path):
    print("=" * 70)
    print(f"FILE: {path.name}")
    print("=" * 70)
    d = docx.Document(str(path))

    print(f"-- 段落数 {len(d.paragraphs)} / 表格数 {len(d.tables)} / 节数 {len(d.sections)}")
    sec = d.sections[0]
    print(f"-- 页面：{sec.page_width} x {sec.page_height} twips, "
          f"左右边距 {sec.left_margin}/{sec.right_margin}")

    print("\n-- 正文结构（样式 | 文本）--")
    n = 0
    for block in iter_block_items(d):
        if isinstance(block, Paragraph):
            txt = block.text.strip()
            if not txt:
                continue
            n += 1
            print(f"[{n:03d}] <{block.style.name}> {txt}")
        else:
            n += 1
            print(f"[{n:03d}] <TABLE {len(block.rows)}x{len(block.columns)}>")
            for r in block.rows:
                cells = [c.text.strip().replace("\n", " / ") for c in r.cells]
                print("        | " + " | ".join(cells))

    for i, s in enumerate(d.sections):
        for name, part in (("页眉", s.header), ("页脚", s.footer)):
            texts = [p.text.strip() for p in part.paragraphs if p.text.strip()]
            if texts:
                print(f"\n-- 第{i + 1}节 {name}：{texts}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        p = Path(arg)
        if not p.exists():
            print(f"[跳过] 找不到 {p}")
            continue
        try:
            dump(p)
        except Exception as exc:
            print(f"[失败] {p.name}: {type(exc).__name__}: {exc}")
        print()
