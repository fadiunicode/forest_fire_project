"""Le support livré reste éditable, en 16:9 et avec ses notes orateur."""

import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}
DECK = Path(__file__).resolve().parents[1] / "presentation/Presentation_Processus_Data.pptx"


def test_powerpoint_huit_slides_editables_et_notes():
    with ZipFile(DECK) as archive:
        assert archive.testzip() is None
        slides = sorted(
            name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+.xml", name)
        )
        notes = [
            name
            for name in archive.namelist()
            if re.fullmatch(r"ppt/notesSlides/notesSlide\d+.xml", name)
        ]
        assert len(slides) == len(notes) == 8
        size = ET.fromstring(archive.read("ppt/presentation.xml")).find("p:sldSz", NS)
        assert int(size.attrib["cx"]) * 9 == int(size.attrib["cy"]) * 16
        for number in (4, 6, 7):
            slide = ET.fromstring(archive.read(f"ppt/slides/slide{number}.xml"))
            assert len(slide.findall(".//a:tbl", NS)) == 1
        for name in slides:
            assert ET.fromstring(archive.read(name)).findall(".//p:sp", NS)
        for name in notes:
            note = ET.fromstring(archive.read(name))
            assert len("".join(node.text or "" for node in note.findall(".//a:t", NS))) > 300
        cover = ET.fromstring(archive.read("ppt/slides/slide1.xml"))
        text = " ".join(node.text or "" for node in cover.findall(".//a:t", NS))
        assert "Présentation" in text and "Processus Data" in text


def test_powerpoint_couvre_bien_tout_le_projet():
    with ZipFile(DECK) as archive:
        slides = []
        for number in range(1, 9):
            doc = ET.fromstring(archive.read(f"ppt/slides/slide{number}.xml"))
            slides.append(" ".join(node.text or "" for node in doc.findall(".//a:t", NS)))
        assert "PROJET COMPLET" in slides[0]
        assert "GRU" in slides[3] and "CNN" in slides[3]
        assert "SHAP" in slides[4]
        assert "TP0" in slides[5] and "TP4" in slides[5]
        assert "TP5" in slides[6] and "TP6" in slides[6]
        assert "29 714" in slides[3] and "26 233" in slides[6]


def test_tableau_powerpoint_reproduit_les_cinq_modeles_sources():
    import json

    manifest = json.loads((DECK.parent / "projet_complet.json").read_text())
    with ZipFile(DECK) as archive:
        slide = ET.fromstring(archive.read("ppt/slides/slide4.xml"))
        rows = slide.findall(".//a:tbl/a:tr", NS)[1:]
        expected = manifest["comparaison_initiale"]["modeles"]
        assert len(rows) == len(expected) == 5
        for row, model in zip(rows, expected, strict=True):
            cells = [
                "".join(text.text or "" for text in cell.findall(".//a:t", NS))
                for cell in row.findall("a:tc", NS)
            ]
            assert cells == [model["modele"]] + [
                f"{model[key]:.3f}".replace(".", ",") for key in ("roc_auc", "pr_auc", "f1")
            ]
