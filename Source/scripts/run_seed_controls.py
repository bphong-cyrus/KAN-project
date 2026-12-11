"""Separate split and initialization effects in the paired knot-update experiment."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import torch
import yaml

from Source.scripts.run_grid_update_bonus import FIELDS, UPDATE_STEPS, run_kan
from Source.scripts.run_official import ROOT, dump, environment, git
from Source.src.data import DatasetBundle, load_frozen_dataset, make_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alternate-data", type=Path, help="Recorded seed-46 split from an earlier run")
    args = parser.parse_args()
    out = args.output
    if out.exists() and any(out.iterdir()):
        parser.error("Output must be empty.")
    out.mkdir(parents=True, exist_ok=True)

    config_path = ROOT / "Source/configs/official_panel.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    grids = config["grids"][:config["grids"].index(10) + 1]
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    official = load_frozen_dataset(ROOT / "results/official/splits", 42, config["dataset"])
    alternate = (DatasetBundle.load(args.alternate_data) if args.alternate_data
                 else make_dataset(**config["dataset"], seed=46))
    if alternate.metadata.get("seed") != 46 or alternate.as_tuple()[0].shape != official.x_train.shape:
        parser.error("Alternate data must be the recorded seed-46 split.")
    alternate_path = alternate.save(out / "alternate_split.pt")
    pairs = [("baseline", 42, 42), ("initialization", 42, 45), ("split", 46, 42)]
    data_by_seed = {42: official, 46: alternate}
    env = environment()
    manifest = dict(status="running", started_at=datetime.now(timezone.utc).isoformat(),
                    code_commit=git("rev-parse", "HEAD"), config=config, grids=grids,
                    active_update_steps_zero_based=list(UPDATE_STEPS),
                    environment={key: env[key] for key in ("os", "python", "cpu", "torch", "torch_threads")},
                    pairs=pairs, splits={str(key): value.metadata for key, value in data_by_seed.items()},
                    alternate_split_sha256=hashlib.sha256(alternate_path.read_bytes()).hexdigest())
    dump(out / "manifest.json", manifest)
    row_count = 0
    fields = ("comparison", "split_seed", "init_seed", *(key for key in FIELDS if key != "seed"))
    try:
        with (out / "runs.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for index, (comparison, split_seed, init_seed) in enumerate(pairs):
                data = data_by_seed[split_seed]
                for update in ((False, True) if index % 2 == 0 else (True, False)):
                    arm = "kan_on" if update else "kan_off"
                    for point in run_kan(data, init_seed, grids, config, update):
                        writer.writerow(dict(comparison=comparison, split_seed=split_seed, init_seed=init_seed,
                                             arm=arm, split_id=data.split_id, **point))
                        file.flush()
                        row_count += 1
                        print(f"{comparison} {arm} step={point['steps']} test RMSE={point['test_rmse']:.8g}",
                              flush=True)
        manifest.update(status="complete", csv_sha256=hashlib.sha256((out / "runs.csv").read_bytes()).hexdigest())
    except BaseException as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        manifest.update(n_rows=row_count, finished_at=datetime.now(timezone.utc).isoformat())
        dump(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
