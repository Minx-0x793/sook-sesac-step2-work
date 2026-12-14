"""발췌 PDF에서 쪽별 요소를 읽고, 제목과 표를 함께 검색할 청크를 만든다."""

import json
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
PDF = ROOT / "data" / "youth_welfare_2026.pdf"
FOOTER = re.compile(r"^(?:(\d+)\s+\d{4}\s+나에게\s+힘이\s+되는\s+복지서비스|청년층\s+(\d+))$")
HEADER = re.compile(r"^\d+\s+([가-힣]+)$")
FIELD = re.compile(r"^Ⅰ\s*(대상|내용|방법|문의)\s*")


def save_json(name, data):
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_docs(name):
    records = json.loads((OUTPUT / name).read_text(encoding="utf-8"))
    return [Document(**record) for record in records]


def save_docs(name, docs):
    save_json(name, [dict(page_content=d.page_content, metadata=d.metadata) for d in docs])


def parse():
    loader = PyPDFLoader(str(PDF), extraction_mode="layout")
    elements = []
    section = title = field = ""
    for page in loader.lazy_load():
        lines = [s.strip().replace("\xa0", " ") for s in page.page_content.splitlines() if s.strip()]
        footer = FOOTER.fullmatch(lines.pop())
        if not footer:
            raise ValueError(f"원본 쪽 번호를 읽을 수 없습니다. PDF {page.metadata['page'] + 1}번째 장")
        number = int(footer.group(1) or footer.group(2))
        header = HEADER.fullmatch(lines[0])
        if header:
            section = header.group(1)
            lines.pop(0)
            title_lines = []
            while lines and not FIELD.match(lines[0]):
                title_lines.append(lines.pop(0))
            title = " ".join(" ".join(title_lines).split())
            field = "본문"
        blocks = []
        for line in lines:
            heading = " ".join(line.split())
            if heading == "자주 하는 질문" or heading.startswith("✔"):
                field = heading.lstrip("✔ ")
                blocks.append((field, []))
                continue
            marker = FIELD.match(line)
            if marker:
                field = marker.group(1)
                line = line[marker.end():]
                blocks.append((field, []))
            if not blocks:
                blocks.append((field, []))
            if line:
                blocks[-1][1].append(line)
        for label, rows in blocks:
            if rows:
                # layout 출력에서 큰 열 간격은 보존하고 단어 사이의 공백만 정리한다.
                text = "\n".join(re.sub(r" {3,}", " | ", row).replace("  ", " ") for row in rows)
                kind = "표 포함" if any(re.search(r"\S {3,}\S", row) for row in rows) else "본문"
                elements.append(Document(page_content=text, metadata={
                    "page": number, "section": section, "title": title, "field": label, "kind": kind,
                }))
    return elements


def make_chunks(elements):
    return [Document(page_content=f"{d.metadata['title']} · {d.metadata['field']}\n{d.page_content}",
                     metadata=d.metadata.copy()) for d in elements]


if __name__ == "__main__":
    save_docs("elements.json", parse())
    elements = load_docs("elements.json")
    chunks = make_chunks(elements)
    save_docs("chunks.json", chunks)
    print(f"{len({d.metadata['page'] for d in elements})}쪽, 요소 {len(elements)}개, 청크 {len(chunks)}개")

