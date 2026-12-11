"""Compare panel checkpoints by run ID and measure, leaving timing separate."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


RMSE = ("train_rmse", "val_rmse", "test_rmse")
IDENTITY = "model config_id activation architecture G k seed split_id params steps max_iter optimizer".split()


def checkpoint_rows(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError(f"Incomplete run: {folder}")
    with (folder / "runs.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = {row["run_id"]: row for row in csv.DictReader(file)}
    if len(rows) != manifest["n_rows"]:
        raise ValueError(f"Unexpected checkpoint count or duplicate ID: {folder}")
    return manifest, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("results/official"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subset", action="store_true", help="Allow a focal run with only matching checkpoint IDs")
    args = parser.parse_args()
    reference, expected = checkpoint_rows(args.reference)
    replay, actual = checkpoint_rows(args.replay)
    if not actual or actual.keys() - expected.keys() or (not args.subset and actual.keys() != expected.keys()):
        raise ValueError("Checkpoint IDs do not match the reference.")

    differences = []
    for run_id, new in actual.items():
        old = expected[run_id]
        row = {"run_id": run_id, **{field: new[field] for field in ("model", "seed", "G", "steps")}}
        row["identity_matches"] = all(old[field] == new[field] for field in IDENTITY)
        row["old_closure_evals"] = int(old["closure_evals"])
        row["new_closure_evals"] = int(new["closure_evals"])
        for field in RMSE:
            before, after = float(old[field]), float(new[field])
            if not all(math.isfinite(value) for value in (before, after)):
                raise ValueError(f"Non-finite {field} at {run_id}")
            row[f"old_{field}"] = before
            row[f"new_{field}"] = after
            row[f"abs_delta_{field}"] = abs(after - before)
        differences.append(row)

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "checkpoints.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(differences[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(differences)
    summary = {
        "reference_commit": reference["code_commit"],
        "replay_commit": replay["code_commit"],
        "environment": {key: replay["environment"][key] for key in ("os", "cpu", "python", "torch", "torch_threads")},
        "input_splits": replay.get("input_splits"),
        "n_rows": len(differences),
        "matching_identity_rows": sum(row["identity_matches"] for row in differences),
        "matching_closure_rows": sum(row["old_closure_evals"] == row["new_closure_evals"] for row in differences),
        "exact_rmse_rows": sum(all(row[f"abs_delta_{field}"] == 0 for field in RMSE) for row in differences),
        "max_absolute_rmse_delta": {field: max(row[f"abs_delta_{field}"] for row in differences) for field in RMSE},
        "reference_csv_sha256": hashlib.sha256((args.reference / "runs.csv").read_bytes()).hexdigest(),
        "replay_csv_sha256": hashlib.sha256((args.replay / "runs.csv").read_bytes()).hexdigest(),
        "checkpoints_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
