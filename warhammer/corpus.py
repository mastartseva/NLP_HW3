import html
import os
import re
import statistics
import textwrap
import unicodedata
from collections import Counter
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from .core import Chunk, Document, file_hash, read_jsonl, write_json, write_jsonl

DATASET_URL = "https://huggingface.co/datasets/d0rj/ru-fandom-wiki"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/3.0/"
WIKI_URL = "https://warhammer40k.fandom.com/ru/wiki/Warhammer_40000_Wiki"


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", html.unescape(text.replace("\r\n", "\n").replace("\r", "\n")))
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", " ")
    text = re.sub(r"(?m)^\s*\[править\]\s*$", "", text, flags=re.I)
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_rows(rows, source: dict):
    counts = Counter(raw=0, empty=0, duplicates=0)
    candidates = []
    for row in rows:
        counts["raw"] += 1
        title = " ".join(clean(str(row["page"] or "")).split())
        body = clean(str(row["content"] or ""))
        if not body or not title:
            counts["empty"] += 1
            continue
        candidates.append((title, body))
    seen = {}
    for title, body in sorted(candidates):
        if body in seen:
            counts["duplicates"] += 1
            if title != seen[body].title and title not in seen[body].metadata["duplicate_titles"]:
                seen[body].metadata["duplicate_titles"].append(title)
            continue
        stable_id = str(uuid5(NAMESPACE_URL, f"{source['repo']}/{source['subset']}\n{title}\n{body}"))
        seen[body] = Document(doc_id=stable_id, title=title, text=body,
                              metadata={**source, "duplicate_titles": []})
    return list(seen.values()), dict(counts)


def prepare(cfg, out: Path, parquet: Path | None):
    if parquet is None and cfg.parquet_file:
        from huggingface_hub import hf_hub_download

        parquet = Path(hf_hub_download(cfg.repo, cfg.parquet_file, repo_type="dataset", revision=cfg.revision))
    if parquet:
        import pyarrow.parquet as pq

        digest = file_hash(parquet)
        if digest != cfg.parquet_sha256:
            raise ValueError(f"Неожиданный SHA-256 корпуса: {digest}")
        batches = pq.ParquetFile(parquet).iter_batches(batch_size=128, columns=["page", "content"])
        rows = (row for batch in batches for row in batch.to_pylist())
    else:
        from datasets import load_dataset

        rows = load_dataset(cfg.repo, cfg.subset, split="train", revision=cfg.revision, streaming=True)
    docs, counts = clean_rows(rows, {
        "repo": cfg.repo, "subset": cfg.subset, "revision": cfg.revision, "license": "CC BY-SA 3.0"
    })
    if not docs:
        raise ValueError("Очищенный корпус пуст")
    path = out / "documents.jsonl"
    write_jsonl(path, docs)
    lengths = sorted(len(doc.text) for doc in docs)
    result = {
        **counts, "documents": len(docs), "characters": sum(lengths),
        "words": sum(len(re.findall(r"\b[^\W_]+\b", doc.text)) for doc in docs),
        "mean_characters": round(statistics.mean(lengths), 2),
        "median_characters": statistics.median(lengths),
        "min_characters": lengths[0], "max_characters": lengths[-1],
        "length_histogram_characters": {
            f"[{lo},{hi})": sum(lo <= length < hi for length in lengths)
            for lo, hi in [(0, 500), (500, 2000), (2000, 10000), (10000, 50000), (50000, lengths[-1] + 1)]
            if hi > lo
        },
        "documents_sha256": file_hash(path), "source_revision": cfg.revision,
    }
    write_json(out / "statistics.json", result)
    return result


def chunks_for(doc: Document, tokenizer, max_tokens: int, overlap: int):
    # Offsets keep original quotes and Markdown aligned with ground-truth evidence.
    prefix = f"search_document: {doc.title}\n"
    budget = max_tokens - len(tokenizer(prefix, add_special_tokens=True)["input_ids"]) - 3
    if budget <= overlap:
        raise ValueError(f"Заголовок занимает бюджет overlap: {doc.title[:80]}")
    offsets = tokenizer(doc.text, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    start = 0
    position = 0
    while start < len(offsets):
        end = min(len(offsets), start + budget)
        if end < len(offsets):
            lower = max(start + overlap + 1, end - budget // 4)
            for boundary in range(end - 1, lower - 1, -1):
                gap = doc.text[offsets[boundary - 1][1]:offsets[boundary][0]]
                if "\n" in gap or doc.text[offsets[boundary - 1][0]:offsets[boundary - 1][1]].endswith("\n"):
                    end = boundary
                    break
        left, right = offsets[start][0], offsets[end - 1][1]
        text = doc.text[left:right]
        while len(tokenizer(prefix + text, add_special_tokens=True)["input_ids"]) > max_tokens:
            end -= 1
            right = offsets[end - 1][1]
            text = doc.text[left:right]
        if text.strip():
            chunk_id = str(uuid5(NAMESPACE_URL, f"{doc.doc_id}:{left}:{right}"))
            yield Chunk(**doc.model_dump(exclude={"text"}), text=text, chunk_id=chunk_id,
                        position=position, char_start=left, char_end=right)
            position += 1
        if end >= len(offsets):
            break
        start = max(start + 1, end - overlap)


def chunk_corpus(out: Path, cfg, tokenizer):
    import json

    path = out / "chunks.jsonl"
    docs = read_jsonl(out / "documents.jsonl", Document)
    write_jsonl(path, (chunk for doc in docs for chunk in chunks_for(doc, tokenizer, cfg.max_tokens, cfg.overlap)))
    stats_path = out / "statistics.json"
    result = json.loads(stats_path.read_text())
    result.update(chunks=sum(1 for _ in read_jsonl(path)), chunks_sha256=file_hash(path),
                  chunking=cfg.model_dump(exclude={"device", "batch_size"}))
    write_json(stats_path, result)
    return result


def corpus_pdf(processed: Path, dest: Path, font: Path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate

    def paragraph(text, style):
        text = html.escape(text)
        def emphasis(match):
            return f"<b>{match[1]}</b>" if match[1] is not None else f"<i>{match[2]}</i>"

        text = re.sub(r"\*\*([^*]+)\*\*|(?<!\*)\*([^*]+)\*(?!\*)", emphasis, text)
        return Paragraph(text, style)

    def page_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("CorpusText", 9)
        canvas.setFillGray(.38)
        canvas.drawString(19 * mm, 12 * mm, "Warhammer 40,000 • корпус")
        canvas.drawRightString(A4[0] - 19 * mm, 12 * mm, str(doc.page))
        canvas.restoreState()

    pdfmetrics.registerFont(TTFont("CorpusText", str(font)))
    bold = font.with_name("Arial Bold.ttf") if font.name == "Arial.ttf" else font.with_name("DejaVuSans-Bold.ttf")
    pdfmetrics.registerFont(TTFont("CorpusBold", str(bold if bold.exists() else font)))
    italic = font.with_name("Arial Italic.ttf") if font.name == "Arial.ttf" else font.with_name("DejaVuSans-Oblique.ttf")
    pdfmetrics.registerFont(TTFont("CorpusItalic", str(italic if italic.exists() else font)))
    pdfmetrics.registerFontFamily("CorpusText", normal="CorpusText", bold="CorpusBold",
                                  italic="CorpusItalic", boldItalic="CorpusBold")
    pdfmetrics.registerFontFamily("CorpusBold", normal="CorpusBold", bold="CorpusBold",
                                  italic="CorpusItalic", boldItalic="CorpusBold")
    body = ParagraphStyle("body", fontName="CorpusText", fontSize=10, leading=13.2, spaceAfter=4)
    title = ParagraphStyle("article", fontName="CorpusBold", fontSize=14, leading=17,
                           spaceBefore=11, spaceAfter=5, keepWithNext=True)
    heading = ParagraphStyle("section", parent=body, fontName="CorpusBold", spaceBefore=4, keepWithNext=True)
    story = [
        paragraph("Warhammer 40,000. Корпус статей", title),
        paragraph("Источник текста — авторы русскоязычной Warhammer 40,000 Wiki (Fandom). "
                  "Снимок и преобразование — d0rj/ru-fandom-wiki, раздел warhammer40k. "
                  "Лицензия текста по карточке датасета — CC BY-SA 3.0. "
                  "Изменения: очистка технических элементов, удаление точных дубликатов и вёрстка.", body),
        paragraph(WIKI_URL, body), paragraph(DATASET_URL, body), paragraph(LICENSE_URL, body),
    ]
    for doc in read_jsonl(processed / "documents.jsonl", Document):
        story.append(paragraph(doc.title, title))
        for line in doc.text.replace("- «\n", "«").splitlines():
            if not line.strip():
                continue
            section = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)
            if section:
                story.append(paragraph(section[1], heading))
                continue
            for piece in textwrap.wrap(line, 2200, break_on_hyphens=False, break_long_words=False):
                story.append(paragraph(piece, body))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pdf.tmp")
    try:
        pdf = SimpleDocTemplate(str(tmp), pagesize=A4, title="Warhammer 40,000 — корпус",
                                topMargin=17 * mm, bottomMargin=19 * mm,
                                leftMargin=19 * mm, rightMargin=19 * mm)
        pdf.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return pdf.page
