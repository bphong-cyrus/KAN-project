"""Compare pykan knot updates with the locked KAN schedule through G=10."""

import argparse
import csv
import hashlib
import importlib.metadata
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from Source.scripts.run_official import ROOT, dump, environment, git
from Source.src.data import load_frozen_dataset, make_dataset
from Source.src.kan_model import _isolated_pykan_state, build_kan, refine_kan
from Source.src.metrics import rmse
from Source.src.mlp_baseline import build_mlp, count_trainable_params, load_mlp_panel_configs

UPDATE_STEPS = range(0, 50, 5)
FIELDS = (
    "arm", "seed", "split_id", "G", "steps", "params", "train_rmse",
    "val_rmse", "test_rmse", "closure_evals", "grid_updates",
    "wall_seconds", "cpu_seconds",
)


def fit(model, data, steps, max_iter, checkpoints, update_knots):
    clock = (time.perf_counter, time.process_time)
    started = tuple(now() for now in clock)
    optimizer = torch.optim.LBFGS(
        [p for p in model.parameters() if p.requires_grad],
        lr=1., max_iter=max_iter, history_size=100, tolerance_grad=1e-12,
        tolerance_change=1e-12, line_search_fn="strong_wolfe",
    )
    evaluations = 0
    updates = 0
    elapsed = [now() - start for now, start in zip(clock, started)]

    def closure():
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        loss = (model(data.x_train) - data.y_train).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        return loss

    for step in range(1, steps + 1):
        started = tuple(now() for now in clock)
        model.train()
        if update_knots and step - 1 in UPDATE_STEPS:
            # Follow pykan.fit's schedule and keep its history policy within a grid.
            with _isolated_pykan_state(), torch.no_grad():
                model.update_grid_from_samples(data.x_train)
            updates += 1
        optimizer.step(closure)
        train = rmse(model, data.x_train, data.y_train)
        val = rmse(model, data.x_val, data.y_val)
        elapsed = [total + (now() - start) for total, now, start in zip(elapsed, clock, started)]
        if step in checkpoints:
            yield dict(
                steps=step, train_rmse=train, val_rmse=val,
                test_rmse=rmse(model, data.x_test, data.y_test),
                closure_evals=evaluations, grid_updates=updates,
                wall_seconds=elapsed[0], cpu_seconds=elapsed[1],
            )


def run_kan(data, seed, grids, config, update_knots):
    model = build_kan(grid=grids[0], seed=seed, k=config["k"])
    stage_steps = config["steps_per_grid"]
    totals = dict(steps=0, closure_evals=0, grid_updates=0, wall_seconds=0., cpu_seconds=0.)
    for index, grid in enumerate(grids):
        if index:
            wall, cpu = time.perf_counter(), time.process_time()
            model = refine_kan(model, grid, data.x_train)
            totals["wall_seconds"] += time.perf_counter() - wall
            totals["cpu_seconds"] += time.process_time() - cpu
        for point in fit(model, data, stage_steps, config["max_iter"], {stage_steps}, update_knots):
            for key in totals:
                totals[key] += point[key]
            yield dict(point, **totals, G=grid, params=count_trainable_params(model))


def run_mlp(data, seed, config, checkpoints):
    panel = load_mlp_panel_configs(ROOT / config["mlp_panel"])
    spec = next(item for item in panel if item.config_id == config["focal_config_id"])
    model = build_mlp(
        spec.input_dim, spec.hidden_widths, activation=spec.activation,
        output_dim=spec.output_dim, bias=spec.bias, init=spec.init, seed=seed, dtype=spec.dtype,
    )
    for point in fit(model, data, checkpoints[-1], config["max_iter"], checkpoints, False):
        yield dict(point, G="", params=count_trainable_params(model))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", type=Path, help="Directory with the recorded data splits")
    args = parser.parse_args()
    split_directory = (args.splits if args.splits.is_absolute() else ROOT / args.splits) if args.splits else None
    split_manifest = split_directory / "manifest.json" if split_directory else None
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Output must be empty.")

    config_path = ROOT / "Source/configs/official_panel.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    grids = config["grids"][:config["grids"].index(10) + 1]
    checkpoints = config["checkpoints"][:len(grids)]
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    env = environment()
    packages = ("numpy", "pykan", "scipy", "PyYAML")
    manifest = dict(
        status="running", started_at=datetime.now(timezone.utc).isoformat(),
        code_commit=git("rev-parse", "HEAD"),
        config=config, grids=grids, checkpoints=checkpoints,
        active_update_steps_zero_based=list(UPDATE_STEPS),
        update_policy="Train only; pykan default update indices per stage; fixed G within stage; PyTorch LBFGS in all arms.",
        timing_scope="Includes optimizer setup/steps, knot updates, refinement, and train/validation RMSE; excludes test RMSE, data/model initialization, and output.",
        environment={key: env[key] for key in ("os", "cpu", "torch", "torch_threads", "interop_threads", "dtype")},
        python=platform.python_version(),
        packages={name: importlib.metadata.version(name) for name in packages},
        source_sha256={
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__).resolve(), config_path, ROOT / config["mlp_panel"],
                ROOT / "Source/src/data.py", ROOT / "Source/src/kan_model.py",
                ROOT / "Source/src/metrics.py", ROOT / "Source/src/mlp_baseline.py",
            )
        },
        splits={}, run_order={},
    )
    if split_manifest and split_manifest.is_file():
        manifest["input_splits"] = {
            "path": str(args.splits),
            "sha256": hashlib.sha256(split_manifest.read_bytes()).hexdigest(),
        }
    dump(out / "manifest.json", manifest)
    n_rows = 0
    try:
        with (out / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            handle.flush()
            for index, seed in enumerate(config["seeds"]):
                data = (
                    load_frozen_dataset(split_directory, seed, config["dataset"])
                    if split_directory
                    else make_dataset(**config["dataset"], seed=seed)
                )
                manifest["splits"][str(seed)] = data.split_id
                arms = ("kan_off", "kan_on") if index % 2 == 0 else ("kan_on", "kan_off")
                manifest["run_order"][str(seed)] = [*arms, "mlp_silu"]
                trials = [(arm, run_kan(data, seed, grids, config, arm == "kan_on")) for arm in arms]
                trials.append(("mlp_silu", run_mlp(data, seed, config, checkpoints)))
                for arm, trajectory in trials:
                    for point in trajectory:
                        writer.writerow(dict(arm=arm, seed=seed, split_id=data.split_id, **point))
                        handle.flush()
                        n_rows += 1
                        print(f"{arm} seed={seed} steps={point['steps']}: test RMSE={point['test_rmse']:.8g}", flush=True)
        manifest["status"] = "complete"
        manifest["csv_sha256"] = hashlib.sha256((out / "runs.csv").read_bytes()).hexdigest()
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = repr(error)
        raise
    finally:
        manifest["n_rows"] = n_rows
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        dump(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
