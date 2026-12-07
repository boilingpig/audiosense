# -*- coding: utf-8 -*-
"""列出模板里所有标题的样式与文字（用 unicode 转义输出，避免控制台乱码）。"""
import sys
from pathlib import Path

import docx

path = Path(sys.argv[1])
doc = docx.Document(str(path))
for i, p in enumerate(doc.paragraphs):
    style = p.style.name if p.style is not None else ""
    if style.startswith("Course Heading"):
        text = p.text.strip()
        print(f"[{i:03d}] {style} | {text.encode('unicode_escape').decode('ascii')}")
