"""Read-only consistency checks for the published manuscript and its archives.

Uses only the standard library; no models, training or evaluation are executed.
"""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((ROOT / "paper/manifest.json").read_text(encoding="utf8"))
    paper = ROOT / "paper" / manifest["paper"]
    assert digest(paper) == manifest["sha256"]
    for key in ["source", "synthetic"]:
        archive = ROOT / "paper" / manifest[key + "_archive"]
        assert digest(archive) == manifest[key + "_sha256"]
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
    with zipfile.ZipFile(ROOT / "paper" / manifest["source_archive"]) as z:
        assert z.read("icml2027/main.pdf") == paper.read_bytes()
        for name in ["figure1", "objectives", "structural", "geometry", "synthetic_recoverability"]:
            assert z.read("icml2027/figures/" + name + ".pdf") == (ROOT / "assets/icml2027" / (name + ".pdf")).read_bytes()
        review = json.loads((ROOT / "supplementary_code/provenance/MANUSCRIPT_ALIGNMENT_REVIEW.json").read_text(encoding="utf8"))
        for row in review["reference_files"]:
            rel = row["path"].removeprefix("manuscript_reference/")
            assert z.read("icml2027/" + rel) == (ROOT / "supplementary_code" / row["path"]).read_bytes()
    sha_text = (ROOT / "supplementary_code.zip.sha256").read_text().split()[0]
    assert digest(ROOT / "supplementary_code.zip") == sha_text
    with zipfile.ZipFile(ROOT / "supplementary_code.zip") as z:
        assert z.testzip() is None
        for p in (ROOT / "supplementary_code").rglob("*"):
            if p.is_file():
                assert z.read("supplementary_code/" + p.relative_to(ROOT / "supplementary_code").as_posix()) == p.read_bytes()
    assert manifest["main_pages"] == 8 and manifest["total_pages"] == 34
    print("[ok] Published PDF SHA-256, source and synthetic archive checksums")
    print("[ok] Five vector figures and current manuscript excerpts match the source archive")
    print("[ok] Supplementary ZIP matches the published directory byte for byte")
    print("[ok] Read-only publication checks; no model execution")


if __name__ == "__main__":
    main()
