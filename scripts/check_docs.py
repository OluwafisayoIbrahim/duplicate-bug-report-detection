"""Check README links, the primary results table, and regenerated chart structure."""
import re
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from scripts import generate_readme_figures as figures


def svg_content(path):
    root = ElementTree.parse(path).getroot()
    ns = {"svg": "http://www.w3.org/2000/svg"}
    assert root.tag == "{http://www.w3.org/2000/svg}svg", path
    labels = ["".join(node.itertext()).strip() for node in root.findall(".//svg:text", ns)]
    # Compare data coordinates relative to the axes, independent of page layout.
    rectangles = {clip.attrib["id"]: clip.find("svg:rect", ns)
                  for clip in root.findall(".//svg:clipPath", ns)}
    marks = []
    for node in root.iter():
        if "clip-path" not in node.attrib:
            continue
        clip_id = node.attrib["clip-path"].removeprefix("url(#").removesuffix(")")
        rect = rectangles[clip_id]
        origin = [float(rect.attrib[key]) for key in ("x", "y")]
        size = [float(rect.attrib[key]) for key in ("width", "height")]
        for mark in node.iter():
            if mark.tag.endswith("}path"):
                values = re.findall(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", mark.attrib["d"])
            elif mark.tag.endswith("}use"):
                values = [mark.attrib["x"], mark.attrib["y"]]
            else:
                continue
            marks.extend((float(v) - origin[i % 2]) / size[i % 2] for i, v in enumerate(values))
    assert labels and marks, path
    return labels, marks


def main():
    readme = Path("README.md").read_text(encoding="utf-8")
    images = set()
    for image, target in re.findall(r"(!?)\[[^\]]*\]\(([^)]+)\)", readme):
        link = urlsplit(target)
        if link.scheme or link.netloc or not link.path:
            continue
        path = Path(unquote(link.path))
        assert path.exists(), f"Broken README link: {path}"
        if image and path.suffix == ".svg":
            images.add(path)

    expected = []
    for dataset in ("eclipse", "issuedupes"):
        for row in figures.read(f"results/final_test/{dataset}_final_summary.csv"):
            expected.append([dataset, row["mode"], figures.NAMES[row["method"]], row["queries"],
                             *(f"{float(row[k]):.4f}" for k in ("Hit1", "Hit5", "Hit10", "MRR"))])
    actual = [[v.strip() for v in line.strip("|").split("|")] for line in readme.splitlines()
              if line.startswith(("| eclipse |", "| issuedupes |")) and line.count("|") == 9]
    assert sorted(actual) == sorted(expected), "README primary results table differs from saved summaries"
    with TemporaryDirectory() as tmp:
        figures.OUT = Path(tmp)
        figures.main()
        generated = {path.name for path in figures.OUT.glob("*.svg")}
        assert generated == {path.name for path in images}, "README figure set differs from generator"
        for path in images:
            labels, marks = svg_content(path)
            generated_labels, generated_marks = svg_content(figures.OUT / path.name)
            assert labels == generated_labels, f"Chart labels differ: {path}"
            assert len(marks) == len(generated_marks) and all(
                math.isclose(x, y, abs_tol=1e-5) for x, y in zip(marks, generated_marks)
            ), f"Plotted data differ: {path}"


if __name__ == "__main__":
    main()
