"""Eval GUI and record_evals.py: remote inference (mixed Open Track) only when --mixed-open allows it."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from colosseum_client.robot_config import RobotClientConfig


@pytest.fixture
def gui(monkeypatch):
    if sys.version_info < (3, 12):
        pytest.skip('Existing review_evals.py uses Python 3.12 f-string syntax')
    for name in ('fastapi', 'uvicorn'):
        pytest.importorskip(name, reason='The GUI is an optional extra')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('eval_gui')
    monkeypatch.setattr(module, 'S', module.State())
    for name in ('OFFLINE', 'MIXED', 'MIXED_ALLOWED'):
        monkeypatch.setattr(module, name, [False])
    monkeypatch.setattr(module.offline, 'ACTIVE', False)
    monkeypatch.setattr(module, 'CONFIG', config(), raising=False)
    monkeypatch.setattr(module, 'check_router', lambda: None)
    monkeypatch.setattr(module, 'key_server_config', lambda: None)
    monkeypatch.setattr(module, 'llm_policies', lambda: False)
    return module


def config(**kw):
    return RobotClientConfig(**{**dict(url='ws://localhost:9980', token='fixture', cameras={}, robot_type='yam',
                                       policy_server_url='ws://localhost:9981', recording=False), **kw})


def test_the_switch_is_refused_without_the_flag(gui):
    with pytest.raises(gui.HTTPException) as error:
        gui.set_mixed({'on': True})
    assert error.value.status_code == 403 and '--mixed-open' in error.value.detail
    assert not gui.MIXED[0] and not gui.snapshot()['mixed_allowed']


def test_the_switch_with_the_flag(gui):
    gui.MIXED_ALLOWED[0] = True
    gui.set_mixed({'on': True})
    assert gui.snapshot()['mixed'] is True
    gui.set_mixed({'on': False})
    assert gui.snapshot()['mixed'] is False


def test_a_config_that_cannot_run_mixed_is_refused(gui, monkeypatch):
    gui.MIXED_ALLOWED[0] = True
    monkeypatch.setattr(gui, 'CONFIG', config(image_encoding='png'))
    with pytest.raises(gui.HTTPException) as error:
        gui.set_mixed({'on': True})
    assert error.value.status_code == 400 and not gui.MIXED[0]
    gui.MIXED[0] = True
    with pytest.raises(gui.HTTPException) as error:
        gui.start_eval({'instruction': 'Stack cups'})
    assert error.value.status_code == 400 and 'Mixed pool' in error.value.detail


@pytest.mark.parametrize('mixed, offline, resume, expected', [
    (True, False, None, True), (False, False, None, False),
    (True, False, 'ev_1', False),  # the Router's assignment decides
    (True, True, None, False), (True, False, 'ev_offline_1', False)])
def test_only_new_online_evals_ask_for_the_mixed_pool(gui, monkeypatch, mixed, offline, resume, expected):
    gui.MIXED[0], gui.OFFLINE[0] = mixed, offline
    asked = []
    monkeypatch.setattr(gui.record_evals, 'record', lambda cfg, **kw: asked.append(kw) or 'ev')
    assert gui.HW.acquire(blocking=False)
    gui.record_thread({'instruction': 'Stack cups', 'resume': resume})
    assert [(kw['mixed_open'], kw['resume']) for kw in asked] == [(expected, resume)]


@pytest.mark.parametrize('extra, expected', [
    ([], False), (['--mixed-open'], True), (['--mixed-open', '--resume', 'ev_1'], False)])
def test_record_evals_flag(tmp_path, monkeypatch, extra, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    record_evals = importlib.import_module('record_evals')
    # record() replaces these for the process; undone after the test
    for name in ('progress', 'prompt_task_difficulty'):
        monkeypatch.setattr(record_evals.ev, name, getattr(record_evals.ev, name))
    for name in ('input', 'print'):
        monkeypatch.setattr(record_evals.ev, name, None, raising=False)
    monkeypatch.setattr(record_evals.lx, 'export_trial', record_evals.lx.export_trial)
    calls = []

    def run(cfg, **kw):
        calls.append(kw)
        folder = tmp_path / 'ev_1'
        folder.mkdir()
        (folder / 'manifest.json').write_text('{}')
    monkeypatch.setattr(record_evals.ev, 'run_evaluation', run)
    monkeypatch.setattr(record_evals.RobotClientConfig, 'from_yaml',
                        lambda path: config(instruction='Stack cups', evaluation_dir=str(tmp_path)))
    monkeypatch.setattr(sys, 'argv', ['record_evals.py', 'robot.yaml', *extra])
    record_evals.main()
    assert [kw['mixed_open'] for kw in calls] == [expected]
