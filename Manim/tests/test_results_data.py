"""Scene 3 must not turn demo, mismatched or untraceable numbers into evidence."""
import copy
import csv
import json
import hashlib
import zipfile
from pathlib import Path

import pytest

from Manim.scenes.results_data import load_results, select_comparison, grid_series, axis_mode


def summary():
    points = []
    for model, error, seconds in [('KAN', 0.2, 4.0), ('MLP', 0.3, 2.0)]:
        points.append({
            'model': model,
            'experiment_id': 'kan_grid_extension' if model == 'KAN' else 'core_panel_mlp',
            'config_id': 'kan_d2_w1_seq' if model == 'KAN' else 'mlp_d2_w11',
            'activation': None if model == 'KAN' else 'silu',
            'architecture': '[2, 1, 1]' if model == 'KAN' else '[2, 11, 1]',
            'G': 10 if model == 'KAN' else None, 'k': 3 if model == 'KAN' else None,
            'steps': 600, 'max_iter': 20, 'params': 45, 'n_seeds': 1,
            'train_rmse_mean': 0.1, 'train_rmse_std': None,
            'test_rmse_mean': error, 'test_rmse_std': None,
            'time_s_mean': seconds, 'run_ids': [f'{model.lower()}_s42_step600'],
        })
    return {'schema_version': '2.0', 'is_demo_fixture': False,
            'generated_at': '2026-11-30T00:00:00Z', 'source_csv': 'runs.csv',
            'code_commit': 'abcdef1', 'task': 'exp_sin_y2', 'split_id': 'split42',
            'scaling_points': points, 'grid_extension_curve': []}


def write_inputs(tmp_path, data=None):
    data = data or summary()
    path = tmp_path / 'summary.json'
    path.write_text(json.dumps(data), encoding='utf-8')
    rows = []
    for p in data['scaling_points']:
        rows.append({
            'run_id': p['run_ids'][0], 'experiment_id': p['experiment_id'],
            'task': data['task'], 'model': p['model'], 'config_id': p['config_id'],
            'activation': p['activation'] or '', 'architecture': p['architecture'],
            'G': p['G'] or '', 'k': p['k'] or '', 'seed': 42, 'split_id': 'split42',
            'params': p['params'], 'train_rmse': p['train_rmse_mean'],
            'val_rmse': 0.15, 'test_rmse': p['test_rmse_mean'],
            'time_s': p['time_s_mean'], 'optimizer': 'LBFGS(max_iter=20,strong_wolfe)',
            'steps': p['steps'], 'max_iter': p['max_iter'], 'closure_evals': 30,
            'config_path': 'Source/configs/example.yaml', 'code_commit': 'abcdef1',
        })
    csv_path = tmp_path / 'runs.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path, csv_path


def test_official_values_are_loaded_only_when_traceable_to_csv(tmp_path):
    path, csv_path = write_inputs(tmp_path)
    result = load_results(path, csv_path=csv_path)
    assert result['scaling_points'][0]['test_rmse_mean'] == 0.2
    assert result['_mode'] == 'official'
    assert len(select_comparison(result, steps=600)) == 2


def test_missing_official_file_does_not_silently_switch_to_demo(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path / 'missing.json')


def test_demo_requires_explicit_opt_in(tmp_path):
    data = summary(); data['is_demo_fixture'] = True
    path, _ = write_inputs(tmp_path, data)
    with pytest.raises(ValueError, match='demo|DEMO'):
        load_results(path)
    assert load_results(path, allow_demo=True)['_mode'] == 'demo'


@pytest.mark.parametrize('field,value', [
    ('test_rmse_mean', float('nan')), ('test_rmse_mean', -0.1),
    ('test_rmse_mean', None), ('params', 0), ('params', True),
    ('test_rmse_std', 0.0), ('time_s_mean', float('inf')),
])
def test_invalid_metrics_and_single_seed_error_bars_are_rejected(tmp_path, field, value):
    data = summary(); data['scaling_points'][0][field] = value
    path, csv_path = write_inputs(tmp_path, data)
    with pytest.raises(ValueError):
        load_results(path, csv_path=csv_path)


def test_summary_cannot_forge_a_lower_test_error_than_source_csv(tmp_path):
    path, csv_path = write_inputs(tmp_path)
    data = summary(); data['scaling_points'][0]['test_rmse_mean'] = 0.0001
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='CSV|csv'):
        load_results(path, csv_path=csv_path)


def test_unknown_run_id_is_rejected(tmp_path):
    path, csv_path = write_inputs(tmp_path)
    data = summary(); data['scaling_points'][0]['run_ids'] = ['not_in_csv']
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='run|CSV'):
        load_results(path, csv_path=csv_path)


def test_mismatched_splits_are_not_presented_as_a_fair_comparison(tmp_path):
    path, csv_path = write_inputs(tmp_path)
    text = csv_path.read_text(encoding='utf-8')
    lines = text.splitlines(); lines[2] = lines[2].replace('split42', 'another_split')
    csv_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    result = load_results(path, csv_path=csv_path)
    assert select_comparison(result, steps=600) == []


def test_checkpoint_selection_does_not_choose_best_test_error(tmp_path):
    path, csv_path = write_inputs(tmp_path)
    result = load_results(path, csv_path=csv_path)
    assert select_comparison(result, steps=200) == []
    assert [p['model'] for p in select_comparison(result, steps=600)] == ['KAN', 'MLP']


def test_duplicate_seed_in_an_aggregate_is_rejected(tmp_path):
    path, csv_path = write_inputs(tmp_path)
    data = summary(); p = data['scaling_points'][0]
    p.update(n_seeds=2, train_rmse_std=0.0, test_rmse_std=0.0,
             run_ids=['kan_s42_step600', 'kan_s42_step600'])
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError):
        load_results(path, csv_path=csv_path)


def test_zero_error_remains_zero_and_uses_linear_axis(tmp_path):
    data = summary(); data['scaling_points'][0]['test_rmse_mean'] = 0.0
    path, csv_path = write_inputs(tmp_path, data)
    result = load_results(path, csv_path=csv_path)
    assert result['scaling_points'][0]['test_rmse_mean'] == 0.0
    assert axis_mode([0.0, 0.3]) == 'linear'
    assert axis_mode([0.001, 0.3]) == 'log'


def test_grid_curve_cannot_hide_decreasing_cumulative_budget(tmp_path):
    path, csv_path = write_inputs(tmp_path)
    result = load_results(path, csv_path=csv_path)
    earlier = copy.deepcopy(result['scaling_points'][0])
    earlier.update(G=5, steps=800)
    result['scaling_points'].append(earlier)
    with pytest.raises(ValueError):
        grid_series(result)


def test_published_demo_fixture_is_rejected_by_official_mode():
    path = Path(__file__).resolve().parents[2] / 'fixtures/tv4_scene03_demo_summary.json'
    with pytest.raises(ValueError, match='demo|DEMO'):
        load_results(path)


def write_multiseed_inputs(tmp_path):
    path, csv_path = write_inputs(tmp_path)
    with csv_path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f)); fields = list(rows[0])
    kan, mlp = rows
    selected = []
    for seed, train, test, seconds in [(42, 0.1, 0.2, 2), (43, 0.2, 0.4, 4), (44, 0.3, 0.6, 6)]:
        row = dict(kan, run_id=f'kan_s{seed}_step600', seed=seed, split_id=f'split{seed}',
                   train_rmse=train, test_rmse=test, time_s=seconds)
        selected.append(row)
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        writer.writerows([*selected, mlp])
    data = summary()
    data['scaling_points'][0].update(
        n_seeds=3, run_ids=['kan_s42_step600', 'kan_s43_step600', 'kan_s44_step600'],
        train_rmse_mean=0.2, train_rmse_std=0.1, test_rmse_mean=0.4,
        test_rmse_std=0.2, time_s_mean=4.0)
    path.write_text(json.dumps(data), encoding='utf-8')
    return path, csv_path


def test_grid_uses_one_fixed_seed_even_when_focal_point_has_three_repeats(tmp_path):
    path, csv_path = write_multiseed_inputs(tmp_path)
    result = load_results(path, csv_path=csv_path)
    assert result['scaling_points'][0]['test_rmse_mean'] == 0.4
    curve = grid_series(result)
    assert curve[0]['test_rmse_mean'] == 0.2
    assert curve[0]['n_seeds'] == 1
    assert curve[0]['run_ids'] == ['kan_s42_step600']


def test_forged_standard_deviation_is_rejected_against_csv(tmp_path):
    path, csv_path = write_multiseed_inputs(tmp_path)
    data = json.loads(path.read_text(encoding='utf-8'))
    data['scaling_points'][0]['test_rmse_std'] = 0.01
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='CSV'):
        load_results(path, csv_path=csv_path)


def write_v21_inputs(tmp_path):
    path, csv_path = write_inputs(tmp_path)
    data = summary()
    data['schema_version'] = '2.1'
    data.pop('task')
    for p in data['scaling_points']:
        p.update(task='exp_sin_y2', seeds=[42], split_ids=['split42'])
    data['source_csv_sha256'] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    manifest = {'status': 'complete', 'n_rows': 2, 'code_commit': 'abcdef1',
                'git_status': '', 'source_sha256': {},
                'time_scope': 'CPU optimizer and train/validation; excludes test',
                'environment': {'cpu': 'Fixture CPU', 'os': 'fixture', 'device': 'cpu',
                                'dtype': 'float64', 'torch_threads': 1},
                'splits': {'42': {'split_id': 'split42'}}}
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    data['manifest'] = str(manifest_path)
    path.write_text(json.dumps(data), encoding='utf-8')
    return path, csv_path, manifest_path


def test_v21_derives_task_and_descriptive_timing_without_rewriting_evidence(tmp_path):
    path, csv_path, _ = write_v21_inputs(tmp_path)
    before = path.read_bytes()
    result = load_results(path, csv_path=csv_path)
    assert result['task'] == 'exp_sin_y2'
    assert result['timing']['comparable'] is True
    assert result['timing']['controlled_benchmark'] is False
    assert result['timing']['scope'] == 'CPU optimizer and train/validation; excludes test'
    assert path.read_bytes() == before


def test_v21_rejects_mixed_tasks(tmp_path):
    path, csv_path, _ = write_v21_inputs(tmp_path)
    data = json.loads(path.read_text(encoding='utf-8'))
    data['scaling_points'][1]['task'] = 'bessel'
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='task'):
        load_results(path, csv_path=csv_path)


def test_v21_rejects_a_csv_hash_mismatch(tmp_path):
    path, csv_path, _ = write_v21_inputs(tmp_path)
    data = json.loads(path.read_text(encoding='utf-8'))
    data['source_csv_sha256'] = '0' * 64
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='SHA|hash'):
        load_results(path, csv_path=csv_path)


def test_v21_rejects_an_incomplete_manifest(tmp_path):
    path, csv_path, manifest_path = write_v21_inputs(tmp_path)
    data = json.loads(manifest_path.read_text(encoding='utf-8')); data['status'] = 'failed'
    manifest_path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='manifest|complete'):
        load_results(path, csv_path=csv_path)


def test_v21_rejects_declared_seed_split_mapping_that_disagrees_with_csv(tmp_path):
    path, csv_path, _ = write_v21_inputs(tmp_path)
    data = json.loads(path.read_text(encoding='utf-8'))
    data['scaling_points'][0]['split_ids'] = ['wrong_split']
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='split'):
        load_results(path, csv_path=csv_path)


def test_v21_requires_verified_snapshot_when_run_used_uncommitted_code(tmp_path):
    path, csv_path, manifest_path = write_v21_inputs(tmp_path)
    data = json.loads(manifest_path.read_text(encoding='utf-8'))
    data.update(git_status='?? Source/scripts/run_official.py',
                source_sha256={'Source/scripts/run_official.py': '0' * 64})
    manifest_path.write_text(json.dumps(data), encoding='utf-8')
    with zipfile.ZipFile(tmp_path / 'source_snapshot.zip', 'w') as z:
        z.writestr('Source/scripts/run_official.py', 'not the hashed code')
    with pytest.raises(ValueError, match='snapshot|SHA|hash'):
        load_results(path, csv_path=csv_path)


def test_overview_projects_same_seed_instead_of_mixing_one_and_three_seed_means(tmp_path):
    path, csv_path = write_multiseed_inputs(tmp_path)
    result = load_results(path, csv_path=csv_path)
    assert select_comparison(result, steps=600) == []
    points = select_comparison(result, steps=600, seed=42)
    assert [p['test_rmse_mean'] for p in points] == [0.2, 0.3]
    assert [p['n_seeds'] for p in points] == [1, 1]
