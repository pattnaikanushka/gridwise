import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEB_SRC = ROOT / 'web' / 'src'


def test_line_charts_have_accessible_names():
    chart = (WEB_SRC / 'components' / 'LineChart.tsx').read_text()
    assert "role='img' aria-label={ariaLabel}" in chart

    for name in ('Desk.tsx', 'Replay.tsx', 'Fleet.tsx'):
        source = (WEB_SRC / 'pages' / name).read_text()
        calls = re.findall(r'<LineChart\b(.*?)\/>', source, re.DOTALL)
        assert calls
        assert all(re.search(r'\bariaLabel\s*=', call) for call in calls)


def test_mobile_layout_and_keyboard_focus_rules_exist():
    css = (WEB_SRC / 'index.css').read_text()
    assert re.search(r':focus-visible\s*\{[^}]*outline:', css)
    assert '@media (max-width: 800px)' in css
    assert '.table-scroll {' in css


def test_app_footer_includes_dataset_and_replay_notice():
    app = (WEB_SRC / 'App.tsx').read_text()
    assert 'Dataset: LEAD 1.0' in app
    assert 'terms are unverified' in app
    assert 'Attribution is not required' not in app
    assert 'Replay of held-out data, not live' in app


def test_method_page_documents_models_splits_and_limitations():
    method = (WEB_SRC / 'pages' / 'Method.tsx').read_text()
    required_phrases = (
        'Seasonal z-score',
        'Isolation Forest',
        'Energy-TTM residual',
        'Energy-TSPulse',
        'XGBoost',
        'split 70/30 at random',
        'last 90 days',
        'not completely leakage-free',
        'substantial overlap is likely',
        'license unverified',
        'no energy-savings claims',
        'physical cause',
        'imperfect',
        'RMSE divided by the mean of the real values',
        'all 192 hours are real readings',
    )
    missing = [p for p in required_phrases if p not in method]
    assert not missing, missing
    stale_phrases = ('schema is still pending', 'Verification needed:', 'Project notes report', 'Attribution is not required')
    assert not [p for p in stale_phrases if p in method]