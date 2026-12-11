"""Read-only manuscript/source and pre-revision execution integrity checks.

Uses only the Python standard library. Never imports or executes model code.
"""
from pathlib import Path
import hashlib
import json
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def read_json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf8"))


def verify_hash(row):
    path = ROOT / row["path"]
    data = path.read_bytes()
    if "size" in row:
        assert len(data) == row["size"], row["path"]
    assert hashlib.sha256(data).hexdigest() == row["sha256"], row["path"]


def main():
    preserved = read_json("provenance/EXECUTION_PRESERVATION.json")
    for row in preserved["files"]:
        verify_hash(row)
    print(f'[ok] Original execution/configuration/result/asset hashes: {len(preserved["files"])}')

    alignment = read_json("provenance/IMPLEMENTATION_ALIGNMENT.json")
    for row in alignment["checks"]:
        lines = (ROOT / row["file"]).read_text(encoding="utf8").splitlines()
        assert all(row["source_text_marker"] in lines[n - 1] for n in row["lines"]), row["setting"]
    print(f'[ok] Primary recipe and implementation markers: {len(alignment["checks"])}')

    review = read_json("provenance/MANUSCRIPT_ALIGNMENT_REVIEW.json")
    for row in review["reference_files"]:
        verify_hash(row)
    assert review["original_execution_files_changed"] is False
    assert review["new_training_inference_calibration_or_benchmarks"] is False
    print(f'[ok] Current manuscript reference hashes: {len(review["reference_files"])}')

    code = (ROOT / "reproduction/fad/core/newthesis_pipeline_final_llama.py").read_text(encoding="utf8")
    runtime = (ROOT / "deployment/web-demo/runtime_code/newthesis_pipeline_final_llama.py").read_text(encoding="utf8")
    assert code == runtime, "Research/deployment core snapshots differ"
    recipe = (ROOT / "reproduction/fad/scripts/run_latest_fad_train.sh").read_text(encoding="utf8")
    wrapper = (ROOT / "reproduction/fad/scripts/run_try_to_recovery_final_llama.sh").read_text(encoding="utf8")
    assert "PRIVATE_DOWN_RANK=128" in recipe and 'PRIVATE_DOWN_RANK="${PRIVATE_DOWN_RANK:-64}"' in wrapper
    assert 'PASS1_VAL_SEED="${SEED}"' in recipe and '--seed "${SEED}"' in wrapper
    assert "Ambient update MSE" in (ROOT / "README.md").read_text(encoding="utf8")
    assert "velocity_pca" in code and "teacher_velocity_pca" in code
    print("[ok] Generic defaults, inherited seed and legacy identifiers preserved")
    print("[ok] Static inspection only; no training, inference, calibration or benchmark executed")


if __name__ == "__main__":
    main()
