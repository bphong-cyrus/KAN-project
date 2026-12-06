"""Input checks for Scene 3. This module never trains, aggregates or writes results.

Official summaries are checked against the referenced CSV. Demo requires an
explicit opt-in, and must remain marked in every frame of the renderer.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
GROUP_FIELDS = ('experiment_id', 'model', 'config_id', 'activation',
                'architecture', 'G', 'k', 'steps', 'max_iter')


def _number(value, name, *, positive=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name}: phải là số hữu hạn.')
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f'{name}: giá trị không hợp lệ: {value!r}.')
    if integer and not isinstance(value, int):
        raise ValueError(f'{name}: phải là số nguyên.')
    return value


def _architecture(value):
    try:
        result = json.loads(value) if isinstance(value, str) else value
    except (ValueError, TypeError) as error:
        raise ValueError('architecture không phải danh sách hợp lệ.') from error
    if not isinstance(result, list) or len(result) < 2:
        raise ValueError('architecture phải có ít nhất đầu vào và đầu ra.')
    for width in result:
        _number(width, 'architecture', positive=True, integer=True)
    return tuple(result)


def _key(point):
    return tuple(_architecture(point[field]) if field == 'architecture'
                 else (point.get(field) or None) for field in GROUP_FIELDS)


def _check_point(point):
    if not isinstance(point, dict):
        raise ValueError('Mỗi điểm phải là object JSON.')
    for field in GROUP_FIELDS + ('run_ids', 'n_seeds', 'params',
                                'train_rmse_mean', 'test_rmse_mean', 'time_s_mean',
                                'train_rmse_std', 'test_rmse_std'):
        if field not in point:
            raise ValueError(f'Thiếu trường {field}.')
    if point['model'] not in ('KAN', 'MLP'):
        raise ValueError('model phải là KAN hoặc MLP.')
    if not point['experiment_id'] or not point['config_id']:
        raise ValueError('experiment_id/config_id không được rỗng.')
    for field in ('params', 'n_seeds', 'steps', 'max_iter'):
        _number(point[field], field, positive=True, integer=True)
    for field in ('train_rmse_mean', 'test_rmse_mean', 'time_s_mean'):
        _number(point[field], field)
    _architecture(point['architecture'])
    if point['model'] == 'KAN':
        for field in ('G', 'k'):
            _number(point[field], field, positive=True, integer=True)
    elif point['G'] is not None or point['k'] is not None:
        raise ValueError('MLP phải để G/k=null.')
    if point['model'] == 'MLP' and point['activation'] not in ('silu', 'tanh', 'relu', 'gelu'):
        raise ValueError('Thiếu/không hỗ trợ activation MLP.')
    ids = point['run_ids']
    if (not isinstance(ids, list) or len(ids) != point['n_seeds']
            or not all(isinstance(x, str) and x for x in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('run_ids phải duy nhất và khớp n_seeds.')
    for field in ('train_rmse_std', 'test_rmse_std'):
        if point['n_seeds'] == 1:
            if point[field] is not None:
                raise ValueError('Một seed phải để std=null, không tạo error bar.')
        else:
            _number(point[field], field)


def _source_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        records = list(csv.DictReader(handle))
    if not records:
        raise ValueError('CSV chính thức chưa có kết quả.')
    rows = {}
    for row in records:
        run_id = row.get('run_id', '')
        if not run_id or run_id in rows:
            raise ValueError('CSV có run_id trống hoặc trùng.')
        rows[run_id] = row
    return rows


def _near(actual, expected, field):
    if not math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-12):
        raise ValueError(f'{field} trong summary không khớp CSV ({actual} / {expected}).')


def _verify_csv(point, rows, commit, ddof):
    selected, splits = [], {}
    for run_id in point['run_ids']:
        if run_id not in rows:
            raise ValueError(f'Không tìm thấy run_id {run_id} trong CSV.')
        row = rows[run_id]
        if any(token in (run_id + row['experiment_id']).lower() for token in ('smoke', 'demo')):
            raise ValueError('CSV chính thức chứa run development/demo.')
        if row['task'] != 'exp_sin_y2':
            raise ValueError('CSV sai task.')
        for field in GROUP_FIELDS:
            if field == 'architecture':
                same = _architecture(row[field]) == _architecture(point[field])
            elif field in ('G', 'k', 'steps', 'max_iter'):
                same = (int(row[field]) if row[field] else None) == point[field]
            else:
                same = (row[field] or None) == (point[field] or None)
            if not same:
                raise ValueError(f'{field} không khớp CSV cho {run_id}.')
        if int(row['params']) != point['params']:
            raise ValueError('params không khớp CSV.')
        code = row['code_commit']
        if (not re.fullmatch(r'[0-9a-fA-F]{7,40}', code)
                or not (code.startswith(commit) or commit.startswith(code))):
            raise ValueError('CSV/summary cần commit mã nguồn sạch, khớp nhau.')
        seed = int(row['seed'])
        if seed in splits or not row['split_id']:
            raise ValueError('Một seed chỉ đóng góp một dòng và cần split_id.')
        splits[seed] = row['split_id']
        for field in ('train_rmse', 'val_rmse', 'test_rmse', 'time_s'):
            try:
                _number(float(row[field]), field)
            except (ValueError, TypeError) as error:
                raise ValueError(f'CSV thiếu/sai {field} tại {run_id}.') from error
        selected.append(row)
    for field in ('train_rmse', 'test_rmse', 'time_s'):
        values = [float(row[field]) for row in selected]
        _near(point[field + '_mean'], statistics.mean(values), field + '_mean')
        if len(values) > 1 and field != 'time_s':
            deviation = statistics.stdev(values) if ddof == 1 else statistics.pstdev(values)
            _near(point[field + '_std'], deviation, field + '_std')
    point['_splits'] = splits
    point['_seed_rows'] = {int(row['seed']): row for row in selected}
    if 'seeds' in point or 'split_ids' in point:
        seeds, identifiers = point.get('seeds', []), point.get('split_ids', [])
        if (len(seeds) != point['n_seeds'] or len(identifiers) != len(seeds)
                or dict(zip(seeds, identifiers)) != splits):
            raise ValueError('seeds/split_ids khai báo không khớp CSV.')


def _record_path(value):
    path = Path(str(value).replace('\\', '/'))
    return path if path.is_absolute() else REPO_ROOT / path


def _manifest_v21(data, rows):
    if not data.get('manifest'):
        raise ValueError('Schema 2.1 cần manifest của lần chạy.')
    path = _record_path(data['manifest'])
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    if manifest.get('status') != 'complete' or manifest.get('n_rows') != len(rows):
        raise ValueError('manifest phải complete và khớp số dòng CSV.')
    if manifest.get('code_commit') != data['code_commit']:
        raise ValueError('manifest/summary không khớp code_commit.')
    for row in rows.values():
        split = manifest.get('splits', {}).get(row['seed'], {}).get('split_id')
        if split != row['split_id'] or row['code_commit'] != manifest['code_commit']:
            raise ValueError('CSV không khớp commit/split của manifest.')
    if manifest.get('git_status', '').strip():
        snapshot = path.parent / 'source_snapshot.zip'
        hashes = manifest.get('source_sha256', {})
        if not hashes or not snapshot.is_file():
            raise ValueError('Run có thay đổi chưa commit cần snapshot và SHA-256.')
        with zipfile.ZipFile(snapshot) as archive:
            for name, expected in hashes.items():
                try:
                    actual = hashlib.sha256(archive.read(name)).hexdigest()
                except KeyError as error:
                    raise ValueError(f'snapshot thiếu {name}.') from error
                if actual != expected:
                    raise ValueError(f'SHA-256 snapshot không khớp: {name}.')
    scope = manifest.get('time_scope', '')
    if data.get('time_scope', scope) != scope:
        raise ValueError('time_scope không khớp manifest.')
    env = manifest.get('environment', {})
    data['timing'] = {
        'comparable': bool(scope and env.get('cpu') and env.get('device') == 'cpu'
                           and env.get('dtype') == 'float64' and env.get('torch_threads')),
        'scope': scope, 'environment_id': f'{env.get("cpu", "unknown")} / {env.get("torch_threads")} thread',
        'controlled_benchmark': False,
        'caveat': 'Máy có tải nền; thời gian chỉ mô tả đợt chạy, không phải benchmark cách ly.',
    }
    data['_manifest_path'] = str(path)
    data['_manifest'] = manifest


def load_results(path, *, csv_path=None, allow_demo=False):
    """Read schema 2.0/2.1; verify CSV and, for 2.1, the execution manifest.

    Optional std_ddof=0|1 selects the declared convention (default sample=1).
    This does not change the group's schema or generate its summary.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Chưa có {path}. Nhận summary chính thức hoặc bật demo rõ ràng.')
    with path.open(encoding='utf-8-sig') as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or data.get('schema_version') not in ('2.0', '2.1'):
        raise ValueError('Cần summary schema_version=2.0 hoặc 2.1.')
    if type(data.get('is_demo_fixture')) is not bool:
        raise ValueError('Phải khai báo is_demo_fixture=true/false.')
    demo = data['is_demo_fixture']
    if demo and not allow_demo:
        raise ValueError('Dữ liệu DEMO: cần bật chế độ demo một cách tường minh.')
    points = data.get('scaling_points')
    if not isinstance(points, list) or not points:
        raise ValueError('scaling_points phải có dữ liệu.')
    if data['schema_version'] == '2.1':
        if {p.get('task') for p in points} != {'exp_sin_y2'}:
            raise ValueError('Các điểm schema 2.1 phải cùng task exp_sin_y2.')
        if data.get('task', 'exp_sin_y2') != 'exp_sin_y2':
            raise ValueError('task cấp summary và từng điểm không khớp.')
        data['task'] = 'exp_sin_y2'
    if data.get('task') != 'exp_sin_y2':
        raise ValueError('Cảnh 3 hiện chỉ hỗ trợ task exp_sin_y2.')
    curve = data.get('grid_extension_curve', [])
    if not isinstance(curve, list):
        raise ValueError('grid_extension_curve phải là danh sách.')
    ddof = data.get('std_ddof', 1)
    if type(ddof) is not int or ddof not in (0, 1):
        raise ValueError('std_ddof phải là 0 hoặc 1.')
    rows = None
    if not demo:
        commit = data.get('code_commit', '')
        if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-fA-F]{7,40}', commit):
            raise ValueError('summary cần code_commit sạch.')
        if csv_path is None:
            source = data.get('source_csv')
            if not isinstance(source, str) or not source:
                raise ValueError('Thiếu source_csv.')
            csv_path = _record_path(source)
        csv_path = Path(csv_path)
        expected_hash = data.get('source_csv_sha256')
        if data['schema_version'] == '2.1' and not expected_hash:
            raise ValueError('Schema 2.1 cần SHA-256 CSV.')
        if expected_hash and hashlib.sha256(csv_path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError('SHA-256 CSV không khớp summary.')
        rows = _source_rows(csv_path)
        data['_source_csv_path'] = str(csv_path)
        if data['schema_version'] == '2.1':
            _manifest_v21(data, rows)
    seen = set()
    for point in points:
        _check_point(point)
        key = _key(point)
        if key in seen:
            raise ValueError('Điểm tổng hợp bị trùng cấu hình/checkpoint.')
        seen.add(key)
        if demo:
            point['_splits'] = {'demo': data.get('split_id', 'demo')}
        else:
            _verify_csv(point, rows, data['code_commit'], ddof)
    for point in curve:
        _check_point(point)
        matching = [p for p in points if _key(p) == _key(point)]
        if not matching or any(point[f] != matching[0][f] for f in
                               ('run_ids', 'params', 'train_rmse_mean', 'test_rmse_mean', 'time_s_mean')):
            raise ValueError('grid_extension_curve phải tham chiếu đúng điểm trong scaling_points.')
    data['_mode'] = 'demo' if demo else 'official'
    data['_path'] = str(path)
    data['_std_ddof'] = ddof
    return data


def _project_seed(point, seed):
    projected = dict(point)
    if '_seed_rows' not in point:  # Explicit demo fixture only.
        return projected
    row = point['_seed_rows'].get(seed)
    if row is None:
        return None
    projected.update(n_seeds=1, run_ids=[row['run_id']], seeds=[seed], split_ids=[row['split_id']],
                     train_rmse_mean=float(row['train_rmse']), train_rmse_std=None,
                     test_rmse_mean=float(row['test_rmse']), test_rmse_std=None,
                     time_s_mean=float(row['time_s']), _splits={seed: row['split_id']})
    return projected


def select_comparison(data, *, steps=600, max_iter=20, seed=None):
    """Choose a predeclared budget and equal seed/split cohorts, never best test."""
    candidates = [p for p in data['scaling_points']
                  if p['steps'] == steps and p['max_iter'] == max_iter]
    if seed is not None:
        candidates = [p for item in candidates if (p := _project_seed(item, seed)) is not None]
    kan = [p for p in candidates if p['model'] == 'KAN'
           and p['experiment_id'] == 'kan_grid_extension'
           and p['config_id'] == 'kan_d2_w1_seq']
    if len(kan) != 1:
        return []
    mlps = [p for p in candidates if p['model'] == 'MLP'
            and p['experiment_id'] == 'core_panel_mlp'
            and p['_splits'] == kan[0]['_splits']]
    return [kan[0], *mlps] if mlps else []


def grid_series(data, *, seed=42):
    """Plot seed 42 consistently, including when only the focal point repeats."""
    points = sorted([dict(p) for p in data['scaling_points'] if p['model'] == 'KAN'
                     and p['experiment_id'] == 'kan_grid_extension'
                     and p['config_id'] == 'kan_d2_w1_seq'], key=lambda p: p['G'])
    if data['_mode'] == 'official':
        for point in points:
            projected = _project_seed(point, seed)
            if projected is None:
                return []
            point.update(projected)
    for a, b in zip(points, points[1:]):
        if (a['G'] >= b['G'] or a['steps'] >= b['steps'] or a['time_s_mean'] > b['time_s_mean']
                or a['max_iter'] != b['max_iter'] or a['k'] != b['k']
                or a['architecture'] != b['architecture'] or a['_splits'] != b['_splits']):
            raise ValueError('Lịch G cần cùng cohort/cấu hình và bước/thời gian tích lũy tăng.')
    return points


def axis_mode(values):
    """Never invent epsilon for zero or a non-positive error-bar endpoint."""
    return 'log' if values and all(value > 0 for value in values) else 'linear'
