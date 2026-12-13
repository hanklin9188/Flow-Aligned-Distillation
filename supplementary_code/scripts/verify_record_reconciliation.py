"""Reconcile existing numerical summaries without model execution (standard library)."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/audit_records"
if not DATA.exists():
    DATA = ROOT / "manuscript_reference/data/audit_records"


def rows(name):
    with (DATA / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = json.loads((DATA / "record_manifest.json").read_text(encoding="utf8"))
    for record in manifest["records"]:
        raw = (DATA / record["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record["sha256"]
        blob = b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
        assert hashlib.sha1(blob).hexdigest() == record["git_blob_sha"]
    original = json.loads((DATA.parent / "verified_results.json").read_text(encoding="utf8"))["results"]
    seed_rows = rows("all_seed_results.csv")
    for objective, displayed in zip(["ce", "kl", "hidden", "ambient", "isotropic", "fad"], original["objectives"]["rows"]):
        group = [row for row in seed_rows if row["objective"] == objective]
        assert sorted(int(row["seed"]) for row in group) == [42, 43, 44]
        values = []
        for field in ["commonsense", "mmlu_0", "mmlu_5"]:
            x = [100 * float(row[field]) for row in group]
            values.extend([statistics.mean(x), statistics.stdev(x)])
        assert [f"{x:.2f}" for x in values] == [f"{x:.2f}" for x in displayed[1:]]
    likelihood = {row["id"]: row for row in rows("perplexity.csv")}
    for row in likelihood.values():
        for dataset in ["wikitext", "c4"]:
            assert math.isclose(math.exp(float(row[dataset + "_nll"])), float(row[dataset + "_ppl"]), rel_tol=1e-12)
    for correction in manifest["corrections"]:
        value = float(likelihood[correction["record_id"]][correction["field"]])
        assert value == correction["unrounded_record"]
        assert f"{value:.3f}" == correction["correct_display"]
    fad_nll = float(likelihood["opt3b_fad"]["c4_nll"])
    replay_nll = float(likelihood["fad_c4r_mild"]["c4_nll"])
    assert round(float(likelihood["opt3b_fad"]["c4_ppl"])) == manifest["restored_fad_c4_ppl"]
    assert math.isclose(fad_nll - replay_nll, manifest["replay_nll_reduction"], abs_tol=1e-12)
    assert math.isclose(100 * (fad_nll - replay_nll) / fad_nll, manifest["replay_relative_nll_reduction_pct"], abs_tol=1e-12)
    appendix = ROOT / "appendix/e_scope.tex"
    if not appendix.exists():
        appendix = ROOT / "manuscript_reference/appendix/e_scope.tex"
    text = appendix.read_text(encoding="utf8")
    assert r"\fadlabel & 14.010 & 1,215,258" in text
    assert "52.67 & 7.533 & 7.189" in text
    print("[ok] Nine archived record files: SHA-256 and original Git blob identifiers")
    print("[ok] Primary objective table: all 36 mean/sample-SD cells match 18 seed rows")
    print("[ok] All 38 unrounded NLL/PPL pairs, two display corrections, and replay arithmetic")
    print("[ok] Current Appendix E agrees with the correction ledger; original measurements unchanged")
    print("[ok] Numerical record checks only; no model execution or new evaluation")


if __name__ == "__main__":
    main()
