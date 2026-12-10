"""Run pykan 0.2.8's fit on the locked seed-42 split through 600 calls."""

import argparse
import importlib.metadata
from pathlib import Path
import time

import torch
import yaml

from Source.scripts.run_official import ROOT, dump, environment, git
from Source.src.data import load_frozen_dataset
from Source.src.kan_model import _isolated_pykan_state, build_kan, refine_kan
from Source.src.metrics import rmse
from Source.src.mlp_baseline import count_trainable_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new result path.")
    config = yaml.safe_load((ROOT / "Source/configs/official_panel.yaml").read_text(encoding="utf-8"))
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_frozen_dataset(ROOT / "results/official/splits", 42, config["dataset"])
    fit_data = dict(train_input=data.x_train, train_label=data.y_train,
                    test_input=data.x_val, test_label=data.y_val)
    model = build_kan(seed=42)
    checkpoints = []
    start = time.process_time()
    for index, grid in enumerate((3, 5, 10), 1):
        if index > 1:
            model = refine_kan(model, grid, data.x_train)
        with _isolated_pykan_state():
            model.fit(fit_data, opt="LBFGS", steps=200, batch=-1, lamb=0., update_grid=True)
        point = dict(G=grid, steps=200 * index, params=count_trainable_params(model),
                     train_rmse=rmse(model, data.x_train, data.y_train),
                     val_rmse=rmse(model, data.x_val, data.y_val),
                     test_rmse=rmse(model, data.x_test, data.y_test))
        checkpoints.append(point)
        print(point, flush=True)
    env = environment()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump(args.output, dict(code_commit=git("rev-parse", "HEAD"), split_id=data.split_id, seed=42,
                           pykan=importlib.metadata.version("pykan"), optimizer="kan.LBFGS via pykan.fit",
                           val_used_for_fit_logging=True, architecture=[2, 1, 1],
                           environment={key: env[key] for key in ("os", "cpu", "python", "torch", "torch_threads")},
                           cpu_seconds_through_last_evaluation=time.process_time() - start,
                           checkpoints=checkpoints))


if __name__ == "__main__":
    main()
