"""Run the locked CPU/float64 panel and preserve its execution evidence."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from Source.src.data import load_frozen_dataset, make_dataset
from Source.src.kan_model import build_kan, refine_kan
from Source.src.metrics import rmse
from Source.src.mlp_baseline import build_mlp, count_trainable_params, load_mlp_panel_configs

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = 'run_id experiment_id task model config_id activation architecture G k seed split_id params train_rmse val_rmse test_rmse time_s optimizer steps max_iter closure_evals config_path code_commit'.split()
TIME_SCOPE = 'perf_counter wall seconds: optimizer creation/steps, train+validation evaluation, KAN refinement; excludes model/data initialization, test evaluation, file IO and logging; cumulative within each trajectory; CPU only'


def git(*args):
    provenance = ROOT / 'submission_source.json'
    if not (ROOT / '.git').exists() and provenance.is_file():
        if args == ('rev-parse', 'HEAD'):
            return json.loads(provenance.read_text(encoding='utf-8'))['code_commit']
        if args == ('status', '--short'):
            return 'Source unpacked from the submission archive.'
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def environment():
    cpu = subprocess.check_output(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'], text=True).strip() if os.name == 'nt' else platform.processor()
    ram = subprocess.check_output(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory'], text=True).strip() if os.name == 'nt' else None
    return dict(os=platform.platform(), cpu=cpu, ram_bytes=int(ram) if ram else None,
                python=sys.version, executable=sys.executable, device='cpu', dtype='float64',
                torch=torch.__version__, cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata['Name']})


def fit(model, data, steps, max_iter, checkpoints, callback):
    start = time.perf_counter()
    optimizer = torch.optim.LBFGS([p for p in model.parameters() if p.requires_grad], lr=1.,
        max_iter=max_iter, history_size=100, tolerance_grad=1e-12,
        tolerance_change=1e-12, line_search_fn='strong_wolfe')
    elapsed = time.perf_counter() - start
    evaluations = 0
    def closure():
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        loss = (model(data.x_train) - data.y_train).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        loss.backward()
        return loss
    for step in range(1, steps + 1):
        start = time.perf_counter()
        model.train()
        optimizer.step(closure)
        train = rmse(model, data.x_train, data.y_train)
        val = rmse(model, data.x_val, data.y_val)
        elapsed += time.perf_counter() - start
        if step in checkpoints:
            # Deliberately outside the timer; never used by optimization or selection.
            callback(dict(steps=step, train_rmse=train, val_rmse=val,
                          test_rmse=rmse(model, data.x_test, data.y_test),
                          time_s=elapsed, closure_evals=evaluations))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', default='Source/configs/official_panel.yaml')
    parser.add_argument('--output', default='results/official')
    parser.add_argument('--splits', type=Path, help='Directory with the recorded data splits')
    parser.add_argument('--focal-check', action='store_true', help='Seed 42, focal MLP, and KAN through G=10 at step 600')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    if args.focal_check:
        if (42 not in config['seeds'] or config['grids'][:3] != [3, 5, 10]
                or config['steps_per_grid'] != 200 or config['checkpoints'][:3] != [200, 400, 600]):
            parser.error('--focal-check requires the official schedule through G=10.')
        config.update(seeds=[42], grids=[3, 5, 10], checkpoints=[200, 400, 600])
    split_directory = ROOT / args.splits if args.splits else None
    split_manifest = split_directory / 'manifest.json' if split_directory else None
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('Output must be empty; use another directory to preserve existing evidence.')
    torch.set_num_threads(config['threads'])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    commit = git('rev-parse', 'HEAD')
    paths = sorted(set([*ROOT.glob('Source/**/*.py'), *ROOT.glob('Source/configs/*.yaml'), *ROOT.glob('analysis/*.py'), ROOT/'Source/requirements.txt']))
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with zipfile.ZipFile(out/'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in paths:
            archive.write(p, p.relative_to(ROOT).as_posix())
    manifest = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(),
        command=subprocess.list2cmdline([sys.executable, '-m', 'Source.scripts.run_official', *sys.argv[1:]]),
        working_directory=str(ROOT), code_commit=commit, git_status=git('status', '--short'),
        source_sha256=hashes, config=config, time_scope=TIME_SCOPE,
        standard_deviation='sample standard deviation across seeds, ddof=1; null for n=1',
        seed_policy='seed controls both initialization and independently generated train/val/test split; models paired within seed',
        environment=environment(), splits={})
    if split_manifest:
        manifest['input_splits'] = dict(path=str(args.splits),
                                       sha256=hashlib.sha256(split_manifest.read_bytes()).hexdigest())
    dump(out/'manifest.json', manifest)
    (out/'requirements-actual.txt').write_text('\n'.join(f'{k}=={v}' for k,v in sorted(manifest['environment']['packages'].items()))+'\n', encoding='utf-8')
    panel = load_mlp_panel_configs(ROOT / config['mlp_panel'])
    rows = []
    def record(model, data, seed, identity, point):
        row = dict(**identity, **point, task=data.metadata['task'], seed=seed, split_id=data.split_id,
                   params=count_trainable_params(model), optimizer=f'LBFGS(max_iter={config["max_iter"]},strong_wolfe)',
                   max_iter=config['max_iter'], config_path=args.config, code_commit=commit)
        row['run_id'] = f'{identity["config_id"]}_g{identity.get("G", "")}_s{seed}_step{point["steps"]}'
        rows.append(row)
        with (out/'runs.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print(f'{row["run_id"]}: test={row["test_rmse"]:.6g}, time={row["time_s"]:.2f}s', flush=True)
    try:
        for seed in config['seeds']:
            data = (load_frozen_dataset(split_directory, seed, config['dataset']) if split_directory
                    else make_dataset(**config['dataset'], seed=seed))
            manifest['splits'][str(seed)] = data.metadata
            dump(out/'manifest.json', manifest)
            model = build_kan(grid=config['grids'][0], seed=seed, k=config['k'])
            totals = dict(time_s=0., closure_evals=0)
            for index, grid in enumerate(config['grids']):
                if index:
                    start = time.perf_counter()
                    model = refine_kan(model, grid, data.x_train)
                    totals['time_s'] += time.perf_counter() - start
                def save_kan(point):
                    point['steps'] += index * config['steps_per_grid']
                    point['time_s'] += totals['time_s']
                    point['closure_evals'] += totals['closure_evals']
                    record(model, data, seed, dict(model='KAN', experiment_id='kan_grid_extension', config_id='kan_d2_w1_seq', activation='', architecture='[2, 1, 1]', G=grid, k=config['k']), point)
                    totals.update(time_s=point['time_s'], closure_evals=point['closure_evals'])
                fit(model, data, config['steps_per_grid'], config['max_iter'], [config['steps_per_grid']], save_kan)
            for cfg in panel:
                if (args.focal_check or seed != config['seeds'][0]) and cfg.config_id != config['focal_config_id']:
                    continue
                model = build_mlp(cfg.input_dim, cfg.hidden_widths, activation=cfg.activation,
                                  output_dim=cfg.output_dim, bias=cfg.bias, init=cfg.init, seed=seed, dtype=cfg.dtype)
                if count_trainable_params(model) != cfg.expected_params:
                    raise ValueError('Parameter count mismatch')
                identity = dict(model='MLP', experiment_id='core_panel_mlp', config_id=cfg.config_id,
                                activation=cfg.activation, architecture=cfg.architecture_str, G='', k='')
                fit(model, data, config['checkpoints'][-1], config['max_iter'], config['checkpoints'],
                    lambda point: record(model, data, seed, identity, point))
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest['status'] = 'failed'
        manifest['error'] = repr(exc)
        raise
    finally:
        manifest['finished_at'] = datetime.now(timezone.utc).isoformat()
        manifest['n_rows'] = len(rows)
        dump(out/'manifest.json', manifest)


if __name__ == '__main__':
    main()
