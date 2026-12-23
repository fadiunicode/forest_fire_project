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
