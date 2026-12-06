"""Report outputs must preserve which seeds and checkpoints their numbers use."""
from pathlib import Path
import hashlib
import json

import pytest

from analysis.build_tv4_artifacts import build_artifacts

ROOT = Path(__file__).resolve().parents[2]


def test_report_separates_seed42_overview_from_three_seed_focal_comparison(tmp_path):
    source = ROOT / 'results/exports/summary.json'
    csv_path = ROOT / 'results/official/runs.csv'
    before = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    build_artifacts(source, tmp_path/'figures', tmp_path/'core.tex', tmp_path/'facts.json')
    facts = json.loads((tmp_path/'facts.json').read_text(encoding='utf-8'))
    assert facts['official_rows'] == 75
    assert facts['overview_seed'] == 42
    assert facts['overview_count'] == 11
    assert facts['focal']['KAN']['n_seeds'] == 3
    assert facts['focal']['MLP']['n_seeds'] == 3
    assert facts['focal']['KAN']['test_rmse_mean'] == pytest.approx(0.3615428969939258)
    assert facts['focal']['MLP']['test_rmse_mean'] == pytest.approx(0.025604095729582704)
    index = json.loads((tmp_path/'figures/source_index.json').read_text(encoding='utf-8'))
    assert len(index['rmse_params']['run_ids']) == 11
    assert len(index['rmse_grid']['run_ids']) == 5
    assert len(index['rmse_time']['run_ids']) == 10
    assert len(index['seed_variability']['run_ids']) == 6
    assert 'kan_d2_w1_seq_g10_s42_step600' in index['rmse_params']['run_ids']
    for name in ['rmse_params', 'rmse_grid', 'rmse_time', 'seed_variability']:
        assert (tmp_path/f'figures/{name}.pdf').read_bytes().startswith(b'%PDF-')
        assert (tmp_path/f'figures/{name}.png').read_bytes().startswith(b'\x89PNG')
    assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == before


def test_invalid_summary_cannot_generate_report_figures(tmp_path):
    data = json.loads((ROOT/'results/exports/summary.json').read_text(encoding='utf-8'))
    data['scaling_points'][0]['test_rmse_mean'] = 0.00001
    source = tmp_path/'invalid.json'; source.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='CSV'):
        build_artifacts(source, tmp_path/'figures', tmp_path/'core.tex', tmp_path/'facts.json')
    assert not list(tmp_path.rglob('*.pdf'))
