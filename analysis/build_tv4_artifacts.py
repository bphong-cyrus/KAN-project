"""Rebuild TV4 figures/tables from validated CSV/JSON, without training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Manim.scenes.results_data import load_results, select_comparison, grid_series, _project_seed


def build_artifacts(summary_path, output_dir, table_path, facts_path):
    data = load_results(summary_path)
    if data['_mode'] != 'official':
        raise ValueError('Bảng/hình báo cáo chỉ nhận kết quả chính thức.')
    overview = select_comparison(data, steps=600, seed=42)
    focal_points = select_comparison(data, steps=600)
    focal = {p['model']: p for p in focal_points
             if p['model'] == 'KAN' or p['config_id'] == 'mlp_d2_w11'}
    curve = grid_series(data, seed=42)
    if not overview or set(focal) != {'KAN', 'MLP'} or len(curve) < 2:
        raise ValueError('Chưa đủ dữ liệu cho tổng quan, cặp trọng tâm và lịch G.')
    mlp_curve = sorted([_project_seed(p, 42) for p in data['scaling_points']
                        if p['config_id'] == 'mlp_d2_w11'], key=lambda p: p['steps'])
    if any(p is None for p in mlp_curve):
        raise ValueError('Lịch MLP cần seed 42 ở mỗi mốc.')
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .18})
    colors = {'KAN': '#0f766e', 'silu': '#b45309', 'tanh': '#7c3aed'}
    index = {'source_csv': data['source_csv'], 'source_csv_sha256': data['source_csv_sha256'],
             'summary_sha256': hashlib.sha256(Path(summary_path).read_bytes()).hexdigest(),
             'run_manifest': data['manifest'], 'std_ddof': data['_std_ddof']}

    def save(fig, name, points, detail):
        fig.tight_layout()
        for suffix in ('pdf', 'png'):
            fig.savefig(out / f'{name}.{suffix}', dpi=200, bbox_inches='tight')
        plt.close(fig)
        index[name] = {'detail': detail, 'run_ids': sorted({rid for p in points for rid in p['run_ids']})}

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for model, activation, marker, legend in [('KAN', None, 'o', 'KAN'),
                                            ('MLP', 'silu', 's', 'MLP SiLU'),
                                            ('MLP', 'tanh', '^', 'MLP Tanh')]:
        points = [p for p in overview if p['model'] == model and
                  (model == 'KAN' or p['activation'] == activation)]
        if points:
            ax.scatter([p['params'] for p in points], [p['test_rmse_mean'] for p in points],
                       color=colors['KAN' if model == 'KAN' else activation], marker=marker,
                       s=65, label=legend, zorder=3)
    for p in overview:
        if p['model'] == 'KAN' or p['config_id'] == 'mlp_d2_w11':
            ax.annotate('KAN G=10' if p['model'] == 'KAN' else 'MLP SiLU, 45P',
                        (p['params'], p['test_rmse_mean']), xytext=(12, 8),
                        textcoords='offset points', fontsize=9)
    ax.set(xscale='log', yscale='log', xlabel='Trainable parameters (log)',
           ylabel='Test RMSE (log)', title='600 outer steps, max_iter=20; same split, seed 42')
    ax.legend()
    save(fig, 'rmse_params', overview, 'All ten MLP configurations + KAN G=10; seed 42 only, 600 outer steps.')

    fig, ax = plt.subplots(figsize=(8, 4.4))
    positions = list(range(len(curve)))
    for field, title, color in [('train_rmse_mean', 'Train', '#2563eb'),
                                 ('test_rmse_mean', 'Test', colors['KAN'])]:
        ax.plot(positions, [p[field] for p in curve], 'o-', label=title, color=color)
    for i, p in enumerate(curve):
        ax.annotate(f'{p["steps"]} steps', (i, p['test_rmse_mean']),
                    xytext=(0, 9), textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(positions, [str(p['G']) for p in curve])
    ax.set(yscale='log', xlabel='G in sequential training order', ylabel='RMSE (log)',
           title='KAN train/test trajectory; seed 42, 200 extra outer steps per stage')
    ax.legend()
    save(fig, 'rmse_grid', curve, 'Raw seed 42 at every G; G and cumulative training budget both change.')

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for points, title, color, marker in [(curve, 'KAN, sequential G', colors['KAN'], 'o'),
                                        (mlp_curve, 'MLP SiLU [2,11,1]', colors['silu'], 's')]:
        ax.plot([p['time_s_mean'] for p in points], [p['test_rmse_mean'] for p in points],
                marker+'-', color=color, label=title)
        # MLP checkpoints cluster tightly in time; keep every marker, but label
        # only its endpoints so intermediate labels cannot obscure each other.
        labeled = points if title.startswith('KAN') else [points[0], points[-1]]
        for p in labeled:
            ax.annotate(str(p['steps']), (p['time_s_mean'], p['test_rmse_mean']),
                        xytext=(4, 6), textcoords='offset points', fontsize=8)
    ax.set(yscale='log', xlabel='Cumulative measured seconds', ylabel='Test RMSE (log)',
           title='Seed 42: observed runtime, background load not isolated')
    ax.legend()
    save(fig, 'rmse_time', [*curve, *mlp_curve], 'Same CPU/timer scope; descriptive runtime, not an isolated-load benchmark.')

    fig, ax = plt.subplots(figsize=(8, 4.4))
    pairs = []
    for offset, model, marker, color in [(-.1, 'KAN', 'o', colors['KAN']),
                                        (.1, 'MLP', 's', colors['silu'])]:
        p = focal[model]
        for i, seed in enumerate((42, 43, 44)):
            one = _project_seed(p, seed)
            if one is None:
                raise ValueError('Cặp trọng tâm cần đủ seed 42/43/44.')
            pairs.append(one)
            y = one['test_rmse_mean']
            ax.scatter(i+offset, y, marker=marker, color=color, s=70,
                       label=model if i == 0 else None, zorder=3)
            ax.annotate(f'{y:.3g}', (i+offset, y), xytext=(0, 10 if model == 'KAN' else -16),
                        textcoords='offset points', ha='center', fontsize=9)
    ax.set_xticks([0, 1, 2], ['42', '43', '44'])
    ax.set(yscale='log', xlabel='Seed (initialization and data split)', ylabel='Test RMSE (log)',
           title='Same 45 parameters, 600 outer steps; all three paired seeds')
    ax.legend()
    save(fig, 'seed_variability', pairs, 'Three raw paired seeds; retain favorable and unfavorable KAN outcomes.')

    def clean(p): return {k: v for k, v in p.items() if not k.startswith('_')}
    facts = {'official_rows': data['_manifest']['n_rows'], 'summary_groups': len(data['scaling_points']),
             'overview_seed': 42, 'overview_count': len(overview), 'overview': [clean(p) for p in overview],
             'focal': {k: clean(v) for k, v in focal.items()}, 'grid_seed42': [clean(p) for p in curve],
             'mlp_seed42': [clean(p) for p in mlp_curve], 'paired_raw': [clean(p) for p in pairs],
             'kan_to_mlp_focal_rmse_ratio': focal['KAN']['test_rmse_mean']/focal['MLP']['test_rmse_mean'],
             'source_csv_sha256': data['source_csv_sha256']}
    table = [r'\begin{table}[htbp]\centering\small',
             r'\caption{Cặp trọng tâm: 45 tham số, 600 outer steps, max\_iter=20. Trung bình và SD mẫu qua seed 42/43/44; thời gian chỉ mô tả lần chạy có tải nền.}\label{tab:core-results}',
             r'\begin{tabularx}{\linewidth}{@{}P{33mm}rrrYr@{}}\toprule',
             r'\textbf{Mô hình} & \textbf{Params} & \textbf{Seed} & \textbf{Train RMSE} & \textbf{Test RMSE $\pm$ SD} & \textbf{Giây}\\\midrule']
    for model in ('KAN', 'MLP'):
        p = focal[model]
        name = r'KAN $[2,1,1]$, $G=10$' if model == 'KAN' else r'MLP SiLU $[2,11,1]$'
        table.append(f'{name} & {p["params"]} & {p["n_seeds"]} & {p["train_rmse_mean"]:.6g} & '
                     f'${p["test_rmse_mean"]:.6g} \\pm {p["test_rmse_std"]:.6g}$ & {p["time_s_mean"]:.2f}'+r'\\')
    table.extend([r'\bottomrule\end{tabularx}', r'\end{table}'])
    table_path = Path(table_path); table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text('\n'.join(table)+'\n', encoding='utf-8')
    index['core_results'] = {'run_ids': sorted({rid for p in focal.values() for rid in p['run_ids']})}
    (out/'source_index.json').write_text(json.dumps(index, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    facts_path = Path(facts_path); facts_path.parent.mkdir(parents=True, exist_ok=True)
    facts_path.write_text(json.dumps(facts, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return facts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--summary', default='results/exports/summary.json')
    parser.add_argument('--output', default='report/figures/tv4')
    parser.add_argument('--table', default='report/tables/core_results.tex')
    parser.add_argument('--facts', default='results/tv4_report_facts.json')
    args = parser.parse_args()
    result = build_artifacts(args.summary, args.output, args.table, args.facts)
    print(f'Built four traced figures and focal table from {result["official_rows"]} official rows.')
