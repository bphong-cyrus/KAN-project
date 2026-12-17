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
            is_kan = p['model'] == 'KAN'
            ax.annotate('KAN G=10' if is_kan else 'MLP SiLU, 45 tham số',
                        (p['params'], p['test_rmse_mean']),
                        xytext=(12, -2) if is_kan else (14, -16),
                        textcoords='offset points',
                        va='center' if is_kan else 'top',
                        arrowprops=None if is_kan else {'arrowstyle': '-', 'color': '#4b5563', 'lw': 0.8},
                        fontsize=9)
    ax.set(xscale='log', yscale='log', xlabel='Số tham số học được (thang logarit)',
           ylabel='RMSE kiểm tra (thang logarit)', title='600 bước tối ưu bên ngoài, tối đa 20 vòng lặp/bước\nCùng cách chia dữ liệu, seed 42')
    ax.legend()
    save(fig, 'rmse_params', overview, 'Mười cấu hình MLP và KAN G=10; riêng seed 42, 600 bước tối ưu bên ngoài.')

    fig, ax = plt.subplots(figsize=(8, 4.4))
    positions = list(range(len(curve)))
    for field, title, color in [('train_rmse_mean', 'Huấn luyện', '#2563eb'),
                                 ('test_rmse_mean', 'Kiểm tra', colors['KAN'])]:
        ax.plot(positions, [p[field] for p in curve], 'o-', label=title, color=color)
    for i, p in enumerate(curve):
        ax.annotate(f'{p["steps"]} bước', (i, p['test_rmse_mean']),
                    xytext=(0, 9), textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(positions, [str(p['G']) for p in curve])
    ax.set(yscale='log', xlabel='Mức lưới G theo thứ tự huấn luyện', ylabel='RMSE (thang logarit)',
           title='Diễn biến RMSE của KAN, seed 42\nMỗi giai đoạn thêm 200 bước tối ưu bên ngoài')
    ax.legend()
    save(fig, 'rmse_grid', curve, 'Dòng gốc của seed 42 ở mọi mức G; mức lưới và ngân sách tích lũy cùng thay đổi.')

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for points, title, color, marker in [(curve, 'KAN, tăng lưới nối tiếp', colors['KAN'], 'o'),
                                        (mlp_curve, 'MLP SiLU [2,11,1]', colors['silu'], 's')]:
        ax.plot([p['time_s_mean'] for p in points], [p['test_rmse_mean'] for p in points],
                marker+'-', color=color, label=title)
        # MLP checkpoints cluster tightly in time; keep every marker, but label
        # only its endpoints so intermediate labels cannot obscure each other.
        labeled = points if title.startswith('KAN') else [points[0], points[-1]]
        for p in labeled:
            ax.annotate(str(p['steps']), (p['time_s_mean'], p['test_rmse_mean']),
                        xytext=(4, 6), textcoords='offset points', fontsize=8)
    ax.set(yscale='log', xlabel='Thời gian tích lũy đo được (giây)', ylabel='RMSE kiểm tra (thang logarit)',
           title='Seed 42: thời gian quan sát\nMáy có tải nền trong đợt chạy')
    ax.legend()
    save(fig, 'rmse_time', [*curve, *mlp_curve], 'Cùng CPU và phạm vi đo; thời gian chỉ mô tả đợt chạy, tải nền chưa được cách ly.')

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
    ax.set(yscale='log', xlabel='Seed (thay đổi cả khởi tạo và cách chia dữ liệu)', ylabel='RMSE kiểm tra (thang logarit)',
           title='Cùng 45 tham số, 600 bước tối ưu bên ngoài\nSo sánh hai mô hình trên cùng ba seed')
    ax.margins(y=.18)
    ax.legend()
    save(fig, 'seed_variability', pairs, 'Hai mô hình trên cùng ba seed; giữ cả kết quả KAN thuận lợi và bất lợi.')

    def clean(p): return {k: v for k, v in p.items() if not k.startswith('_')}
    facts = {'official_rows': data['_manifest']['n_rows'], 'summary_groups': len(data['scaling_points']),
             'overview_seed': 42, 'overview_count': len(overview), 'overview': [clean(p) for p in overview],
             'focal': {k: clean(v) for k, v in focal.items()}, 'grid_seed42': [clean(p) for p in curve],
             'mlp_seed42': [clean(p) for p in mlp_curve], 'paired_raw': [clean(p) for p in pairs],
             'kan_to_mlp_focal_rmse_ratio': focal['KAN']['test_rmse_mean']/focal['MLP']['test_rmse_mean'],
             'source_csv_sha256': data['source_csv_sha256']}
    table = [r'\begin{table}[htbp]\centering\small',
             r'\caption{Cặp trọng tâm: 45 tham số, 600 bước tối ưu bên ngoài, tối đa 20 vòng lặp/bước. Trung bình và độ lệch chuẩn mẫu qua seed 42/43/44; thời gian chỉ mô tả lần chạy có tải nền.}\label{tab:core-results}',
             r'\setlength{\tabcolsep}{3pt}\begin{tabularx}{\linewidth}{@{}P{33mm}rrrYr@{}}\toprule',
             r'\textbf{Mô hình} & \textbf{Tham số} & \textbf{Số seed} & \textbf{\shortstack{RMSE\\huấn luyện}} & \textbf{\shortstack{RMSE kiểm tra\\$\pm$ độ lệch chuẩn}} & \textbf{Giây}\\\midrule']
    for model in ('KAN', 'MLP'):
        p = focal[model]
        name = r'KAN $[2,1,1]$, $G=10$' if model == 'KAN' else r'MLP SiLU $[2,11,1]$'
        table.append(f'{name} & {p["params"]} & {p["n_seeds"]} & {p["train_rmse_mean"]:.6f} & '
                     f'${p["test_rmse_mean"]:.6f} \\pm {p["test_rmse_std"]:.6f}$ & {p["time_s_mean"]:.2f}'+r'\\')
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
