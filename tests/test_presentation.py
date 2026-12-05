"""Check the downloadable submission artifact on every push and pull request."""

import posixpath
from pathlib import PurePosixPath
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from warhammer.core import ROOT


def test_downloadable_presentation_has_slides_notes_and_linked_parts():
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with ZipFile(ROOT / "docs/warhammer-rag.pptx") as deck:
        assert deck.testzip() is None
        parts = set(deck.namelist())
        links = {}
        for name in parts:
            if not name.endswith(".rels"):
                continue
            rels = PurePosixPath(name)
            owner = rels.parent.parent / rels.name.removesuffix(".rels")
            targets = {}
            for rel in ET.fromstring(deck.read(name)):
                if rel.get("TargetMode") == "External":
                    continue
                target = unquote(rel.attrib["Target"]).split("#", 1)[0]
                if not target:
                    continue
                path = posixpath.normpath(posixpath.join(str(owner.parent), target)).lstrip("/")
                assert path in parts, f"{name} links to missing part {path}"
                targets[rel.attrib["Id"]] = (rel.attrib["Type"].split("/")[-1], path)
            links[str(owner)] = targets

        presentation = ET.fromstring(deck.read("ppt/presentation.xml"))
        slides = presentation.findall("./{*}sldIdLst/{*}sldId")
        assert slides
        for slide in slides:
            kind, path = links["ppt/presentation.xml"][slide.attrib[f"{{{office}}}id"]]
            assert kind == "slide"
            assert ET.fromstring(deck.read(path)).find(".//{*}t") is not None
            notes, = [part for kind, part in links[path].values() if kind == "notesSlide"]
            assert any(t.text and t.text.strip() for t in ET.fromstring(deck.read(notes)).iterfind(".//{*}t"))


def test_presentation_examples_match_reviewed_generations_and_judge_rubrics():
    import json

    evidence = json.loads((ROOT / "results/dev-generated-question-examples.json").read_text())
    kinds = {"factqa", "retrievalqa", "hallucinationqa", "multihopqa", "numericqa"}
    assert sorted(row["dataset"] for row in evidence["examples"]) == sorted(kinds)
    with ZipFile(ROOT / "docs/warhammer-rag.pptx") as deck:
        slides = {}
        for path in deck.namelist():
            if path.startswith("ppt/slides/slide") and path.endswith(".xml"):
                root = ET.fromstring(deck.read(path))
                slides[path] = {e.text for e in root.iterfind(".//{*}t")}
        for row in evidence["examples"]:
            selected = {row["accepted"], row["rejected"]}
            assert len(selected) == 2
            assert selected <= {q for draft in row["raw_outputs"] for q in draft.values()}
            slide, = [path for path, texts in slides.items() if selected <= texts]
            rels = PurePosixPath(slide)
            linked = ET.fromstring(deck.read(str(rels.parent / "_rels" / (rels.name + ".rels"))))
            note, = [r.attrib["Target"] for r in linked if r.attrib["Type"].endswith("/notesSlide")]
            note_path = posixpath.normpath(posixpath.join(str(rels.parent), note)).lstrip("/")
            note_text = " ".join(ET.fromstring(deck.read(note_path)).itertext())
            rubric = (ROOT / "prompts" / f"judge_{row['dataset']}.txt").read_text().strip()
            assert row["dev_id"] in note_text
            assert " ".join(rubric.split()) in " ".join(note_text.split())
