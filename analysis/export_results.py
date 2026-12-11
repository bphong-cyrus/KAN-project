"""Validate official evidence; export CSV/Markdown/LaTeX tables, JSON, PNG/PDF."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

GROUP = 'experiment_id task model config_id activation architecture G k steps max_iter'.split()
METRICS = ['train_rmse', 'val_rmse', 'test_rmse', 'time_s', 'closure_evals']


def aggregate(rows):
    groups = defaultdict(list)
    ids = set()
    for row in rows:
        if row['run_id'] in ids or 'smoke' in row['experiment_id'].lower() or 'smoke' in row['run_id'].lower():
            raise ValueError('Duplicate run_id or smoke data in official results')
        ids.add(row['run_id'])
        for metric in METRICS:
            if not math.isfinite(float(row[metric])) or float(row[metric]) < 0:
                raise ValueError(f'Invalid {metric}')
        groups[tuple(row[k] for k in GROUP)].append(row)
    points = []
    for key, values in groups.items():
        seeds = [int(v['seed']) for v in values]
        if len(set(seeds)) != len(seeds):
            raise ValueError('At most one observation per seed/group is allowed')
        params = {int(v['params']) for v in values}
        if len(params) != 1:
            raise ValueError('Inconsistent parameter counts across seeds')
        point = dict(zip(GROUP, key), params=params.pop(), n_seeds=len(values),
                     seeds=seeds, split_ids=[v['split_id'] for v in values], run_ids=[v['run_id'] for v in values])
        for k in ['steps', 'max_iter', 'G', 'k']:
            point[k] = int(point[k]) if point[k] else None
        for metric in METRICS:
            numbers = [float(v[metric]) for v in values]
            point[metric+'_mean'] = mean(numbers)
            point[metric+'_std'] = stdev(numbers) if len(numbers) > 1 else None
        points.append(point)
    return points


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--input', default='results/official')
    parser.add_argument('--output', default='results/exports')
    args = parser.parse_args()
    source, out = Path(args.input), Path(args.output)
    manifest = json.loads((source/'manifest.json').read_text(encoding='utf-8-sig'))
    if manifest['status'] != 'complete':
        parser.error('Only a completed run can be exported as official results')
    with (source/'runs.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len(rows) != manifest['n_rows']:
        raise ValueError('CSV row count does not match completed manifest')
    for row in rows:
        if row['code_commit'] != manifest['code_commit'] or row['split_id'] != manifest['splits'][row['seed']]['split_id']:
            raise ValueError('Row provenance does not match manifest')
    points = aggregate(rows)
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(schema_version='2.1', is_demo_fixture=False, generated_at=datetime.now(timezone.utc).isoformat(),
                   source_csv=(source/'runs.csv').as_posix(), source_csv_sha256=hashlib.sha256((source/'runs.csv').read_bytes()).hexdigest(),
                   code_commit=manifest['code_commit'], manifest=(source/'manifest.json').as_posix(),
                   std_ddof=1, time_scope=manifest['time_scope'], seed_policy=manifest['seed_policy'],
                   scaling_points=points, grid_extension_curve=[p for p in points if p['model']=='KAN'])
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    fields = [k for k in points[0] if k not in ['seeds', 'split_ids', 'run_ids']]
    with (out/'table.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(points)
    columns = ['model', 'config_id', 'G', 'steps', 'params', 'n_seeds', 'train_rmse_mean', 'val_rmse_mean', 'test_rmse_mean', 'test_rmse_std', 'time_s_mean']
    def fmt(value):
        return '--' if value is None else (f'{value:.6g}' if isinstance(value, float) else str(value))
    table = [' | '.join(columns), ' | '.join(['---']*len(columns))]
    table += [' | '.join(fmt(p[k]) for k in columns) for p in points]
    (out/'table.md').write_text('\n'.join(table)+'\n', encoding='utf-8')
    latex = ['\\begin{tabular}{'+'l'*len(columns)+'}', ' & '.join(k.replace('_', '\\_') for k in columns)+r' \\', r'\hline']
    latex += [' & '.join(fmt(p[k]).replace('_', '\\_') for k in columns)+r' \\' for p in points]
    (out/'table.tex').write_text('\n'.join(latex+['\\end{tabular}'])+'\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Separate each outer-step budget; do not mix checkpoints as independent seeds.
    for steps in sorted({p['steps'] for p in points}):
        fig, ax = plt.subplots(figsize=(8, 5))
        for p in points:
            if p['steps'] != steps:
                continue
            ax.errorbar(p['params'], p['test_rmse_mean'], yerr=p['test_rmse_std'],
                        fmt='o' if p['model']=='KAN' else 's', capsize=4,
                        label=f'{p["config_id"]} G={p["G"]} (n={p["n_seeds"]})')
        ax.set(xscale='log', yscale='log', xlabel='Trainable parameters', ylabel='Test RMSE', title=f'KAN–MLP: {steps} outer steps, max_iter=20')
        ax.legend(fontsize=6)
        fig.tight_layout()
        for suffix in ['png', 'pdf']:
            fig.savefig(out/f'scaling_step{steps}.{suffix}', dpi=180)
        plt.close(fig)
    print(f'Exported {len(rows)} runs into {len(points)} groups: {out}')


if __name__ == '__main__':
    main()
