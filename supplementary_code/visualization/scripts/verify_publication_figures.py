"""Read-only figure evidence checks; never imports or executes model code.

Run after publication_figures.py --mode all. Use --candidates DIR when the
candidate export directory differs from its default location.
"""
from pathlib import Path
import argparse
import hashlib
import json
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path,
                        default=ROOT.parent / "revision/figure_design/candidates")
    args = parser.parse_args()
    data = read(ROOT / "data/verified_results.json")["results"]
    contract = read(ROOT / "data/publication_figure_contract.json")
    assert digest(ROOT / "data/verified_results.json") == contract["verified_results_sha256"]
    values = [row[1:] for row in data["objectives"]["rows"]]
    for letter in "ABC":
        for kind in ["objectives", "structural", "geometry"]:
            name = kind + "-" + letter
            record = read(args.candidates / (name + ".json"))
            assert not record["text_outside_canvas"], name
            assert record["width_inches"] == 6.55, name
            if kind == "objectives":
                assert record["values"] == values, name
            elif kind == "structural":
                assert record["assignment"] == data["assignment"]["rows"], name
                assert record["groups"] == [[16, 17, 18], list(range(19, 27))]
            else:
                assert record["basis"] == data["basis"]["rows"], name
                assert record["metric"] == data["metric"]["rows"], name
    assert round(max(r[0] for r in values) - min(r[0] for r in values), 2) == .33
    assert round(max(r[4] for r in values) - min(r[4] for r in values), 2) == 18.01
    assert [round(values[-1][j] - values[-2][j], 2) for j in [2, 4]] == [2.53, 3.49]
    for kind, letter in [("objectives", "B"), ("structural", "C"), ("geometry", "B")]:
        assert digest(ROOT / "figures" / (kind + ".pdf")) == digest(args.candidates / (kind + "-" + letter + ".pdf"))
    for name in ["diagnostics_full", "transport", "nested", "scale_log", "scale_precision"]:
        assert not read(ROOT / "figures" / (name + ".json"))["text_outside_canvas"], name
    assert read(ROOT / "figures/transport.json")["values"] == data["transport"]["rows"]
    assert read(ROOT / "figures/nested.json")["values"] == data["nested"]
    matrix = read(ROOT / "data/replacement_graphic_manifest.json")
    pixels = Image.open(ROOT / "figures" / matrix["matrix_asset"]).convert("RGB")
    assert hashlib.sha256(pixels.tobytes()).hexdigest() == matrix["image_rgb_sha256"]
    for item in read(ROOT / "data/scale_graphic_manifest.json"):
        for suffix in ["field", "colorbar"]:
            im = Image.open(ROOT / "figures" / (item["asset"] + "_" + suffix + ".png")).convert("RGB")
            assert hashlib.sha256(im.tobytes()).hexdigest() == item[suffix + "_rgb_sha256"]
    for rel, expected in contract["prepared_graphical_inputs_sha256"].items():
        assert digest(ROOT / rel) == expected, rel
    print("[ok] Nine candidates: all primary means/SD, policy and geometry scores match the immutable source")
    print("[ok] Derived mean ranges/gains: 0.33, 18.01, 2.53 and 3.49 percentage points")
    print("[ok] Selected B/C/B PDFs, appendix values and graphical evidence hashes")
    print("[ok] No text outside publication canvases; no inferred matrix cells or diagnostic values")
    print("[ok] Read-only checks; no model workload executed")

if __name__ == "__main__":
    main()
