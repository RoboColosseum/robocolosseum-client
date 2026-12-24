"""Submitting from the eval GUI: blank event labels are refused before the Router client starts."""
import importlib
import json
from pathlib import Path
import sys

import pytest

EVENTS = {'drop': 'no', 'damage': 'no', 'spill': 'not_applicable'}


@pytest.fixture
def gui(tmp_path, monkeypatch):
    if sys.version_info < (3, 12):
        pytest.skip('Existing review_evals.py uses Python 3.12 f-string syntax')
    pytest.importorskip('fastapi', reason='The GUI is an optional extra')
    pytest.importorskip('uvicorn', reason='The GUI is an optional extra')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('eval_gui')
    monkeypatch.setattr(module.rv, 'ROOT', tmp_path, raising=False)  # main() sets it
    module.sent = []
    monkeypatch.setattr(module.rv, 'router', lambda eid, action, reason='': module.sent.append((eid, action)) or 'sent')
    (tmp_path / 'ev').mkdir()
    (tmp_path / 'ev/manifest.json').write_text(json.dumps({'assignment': {
        'id': 'ev', 'runs': [{'id': 'run_a', 'side': 'A'}, {'id': 'run_b', 'side': 'B'}]}}))
    return module


def body(action, b_events):
    return {'action': action, 'score_A': '20', 'score_B': '0', 'preference': 'A', 'feedback': 'x',
            'task_difficulty': '9', 'b6': {'run_a': EVENTS, 'run_b': b_events}}


def test_submit_with_a_blank_event_is_refused_before_the_router(gui, monkeypatch):
    monkeypatch.setattr(gui.offline, 'is_offline', lambda eid: False)
    with pytest.raises(gui.HTTPException) as error:
        gui.act_eval('ev', body('submit', {**EVENTS, 'spill': ''}))
    assert error.value.status_code == 400 and 'Drop, Damage and Spill' in error.value.detail
    assert gui.sent == []


def test_complete_submit_and_partial_draft_still_work(gui, monkeypatch):
    monkeypatch.setattr(gui.offline, 'is_offline', lambda eid: False)
    gui.act_eval('ev', body('save', {}))
    assert gui.sent == []
    gui.act_eval('ev', body('submit', EVENTS))
    assert gui.sent == [('ev', 'submit')]


def test_offline_result_can_be_kept_with_blank_events(gui, monkeypatch):
    monkeypatch.setattr(gui.offline, 'is_offline', lambda eid: True)
    gui.act_eval('ev', body('submit', {}))
    assert gui.sent == []
    assert json.loads((gui.rv.ROOT / 'ev/manifest.json').read_text())['kept_offline'] is True
