"""Old local evaluations are deleted at start; recent, unfinished and unrelated folders stay."""
import fcntl
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from colosseum_client.eval_cleanup import TRASH, clean_old_evals

NOW = time.time()
SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


def make(root, name, days, **manifest):
    folder = root / name
    frames = folder / 'run_a/head_image'
    frames.mkdir(parents=True)
    (frames / '000000.png').write_bytes(b'x' * 100)
    (folder / 'manifest.json').write_text(json.dumps({'assignment': {'id': name}, 'outcomes': {}, **manifest}))
    age(folder, days)
    return folder


def age(folder, days):
    for path in folder.rglob('*'):
        os.utime(path, (NOW - days * 86400,) * 2)


def clean(root, **kw):
    return clean_old_evals(root, now=NOW, **{'log': lambda _: None, **kw})


@pytest.mark.parametrize('manifest', [
    {}, {'outcomes': {'A': {'success': False}}}, {'discarded': True}, {'kept_offline': True, 'result': {}},
    {'review': 'superseded', 'result': {}}, {'submitted': True, 'datasets_uploaded': {'run_a': True}}])
def test_old_evals_are_deleted(tmp_path, manifest):
    folder = make(tmp_path, 'ev_old', 8, **manifest)
    assert clean(tmp_path) == ['ev_old'] and not folder.exists() and not list(tmp_path.iterdir())


@pytest.mark.parametrize('manifest', [
    {'review': 'pending'}, {'result': {}}, {'submitted': True, 'result': {}},
    {'submitted': True, 'datasets_uploaded': {'run_a': False}}])
def test_unfinished_evals_stay_and_are_named(tmp_path, manifest):
    folder = make(tmp_path, 'ev_wait', 30, **manifest)
    lines = []
    assert clean(tmp_path, log=lines.append) == [] and (folder / 'run_a/head_image/000000.png').exists()
    assert len(lines) == 1 and 'ev_wait' in lines[0]


def test_submitted_evals_go_when_this_station_does_not_upload(tmp_path):
    make(tmp_path, 'ev_old', 8, submitted=True)
    assert clean(tmp_path, skip_upload=True) == ['ev_old']


def test_recent_evals_stay(tmp_path):
    make(tmp_path, 'ev_new', 6)
    resumed = make(tmp_path, 'ev_resumed', 30)
    os.utime(resumed / 'run_a/head_image/000000.png', (NOW, NOW))
    assert clean(tmp_path) == []


def test_keep_days(tmp_path):
    make(tmp_path, 'ev_a', 3)
    make(tmp_path, 'ev_b', 300)
    assert clean(tmp_path, keep_days=0) == []
    assert clean(tmp_path, keep_days=2) == ['ev_a', 'ev_b']


def test_other_folders_and_links_stay(tmp_path):
    root = tmp_path / 'evals'
    make(root, 'notes', 90)
    make(root, 'ev_copy', 90, assignment={'id': 'ev_other'})
    (make(root, 'ev_broken', 90) / 'manifest.json').write_text('{')
    age(root / 'ev_broken', 90)
    (root / 'ev_bare').mkdir()
    outside = make(tmp_path / 'elsewhere', 'ev_linked', 90)
    (root / 'ev_linked').symlink_to(outside)
    before = sorted(p.name for p in root.iterdir())
    assert clean(root) == [] and sorted(p.name for p in root.iterdir()) == before and outside.exists()


def test_a_link_inside_an_eval_is_not_followed(tmp_path):
    root, target = tmp_path / 'evals', tmp_path / 'data'
    folder = make(root, 'ev_old', 8)
    target.mkdir()
    (target / 'keep.txt').write_text('x')
    os.utime(target / 'keep.txt', (NOW - 9e6,) * 2)
    (folder / 'run_a/link').symlink_to(target)
    clean(root)
    assert (target / 'keep.txt').exists()


def test_an_eval_being_uploaded_stays(tmp_path):
    lock = make(tmp_path, 'ev_busy', 8) / 'run_a/.dataset-operation.lock'
    with lock.open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        assert clean(tmp_path) == []
    assert clean(tmp_path) == ['ev_busy']


def test_an_interrupted_deletion_is_finished_and_previews_go(tmp_path):
    root, cache = tmp_path / 'evals', tmp_path / 'cache'
    make(root, 'ev_old', 8)
    (root / f'{TRASH}ev_half/run_a').mkdir(parents=True)
    for name in ('ev_old', 'ev_new'):
        (cache / name).mkdir(parents=True)
    assert clean(root, cache=cache) == ['ev_old'] and not list(root.iterdir())
    assert [p.name for p in cache.iterdir()] == ['ev_new']


def test_a_failed_deletion_does_not_stop_the_start(tmp_path, monkeypatch):
    make(tmp_path, 'ev_old', 8)
    monkeypatch.setattr(Path, 'rename', lambda *a: (_ for _ in ()).throw(PermissionError('no')))
    lines = []
    assert clean(tmp_path, log=lines.append) == [] and 'PermissionError' in lines[0]


def test_a_missing_folder_is_fine(tmp_path):
    assert clean(tmp_path / 'none') == []


@pytest.mark.parametrize('args,left', [([], ['ev_new']), (['--keep-days', '0'], ['ev_new', 'ev_old'])])
def test_the_gui_cleans_before_it_serves(tmp_path, monkeypatch, args, left):
    if sys.version_info < (3, 12):
        pytest.skip('Existing review_evals.py uses Python 3.12 f-string syntax')
    for name in ('fastapi', 'uvicorn'):
        pytest.importorskip(name, reason='The GUI is an optional extra')
    monkeypatch.syspath_prepend(str(SCRIPTS))
    gui = importlib.import_module('eval_gui')
    root = tmp_path / 'evals'
    make(root, 'ev_old', 8)
    make(root, 'ev_new', 1)
    config = tmp_path / 'robot.yaml'
    config.write_text(f'url: ws://localhost:9980\ntoken: fixture\ntest: true\nevaluation_dir: {root}\n')
    seen = []
    monkeypatch.setattr(gui.uvicorn, 'run', lambda *a, **k: seen.extend(sorted(p.name for p in root.iterdir())))
    monkeypatch.setattr(gui.offline, 'install', lambda *a: None)
    monkeypatch.setattr(gui, 'install_hooks', lambda: None)
    monkeypatch.setattr(gui, 'KEYS', {})
    monkeypatch.setattr(gui, 'use_config_key_names', lambda _: None, raising=False)
    for name in ('CONFIG', 'ROOT', 'CACHE'):
        monkeypatch.setattr(gui.rv, name, None, raising=False)
    monkeypatch.setattr(sys, 'stdout', sys.stdout)
    monkeypatch.setattr(sys, 'stderr', sys.stderr)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['eval_gui.py', '--config', str(config), '--llm-keys', str(tmp_path / 'none'),
                                      '--claude-env', str(tmp_path / 'none'), *args])
    gui.main()
    assert seen == left


def test_the_nscc_launcher_checks_keep_days():
    result = subprocess.run(['bash', str(SCRIPTS / 'run_nscc_eval.sh'), '-e', 'yam', '--keep-days', 'x'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode and '--keep-days must be a number' in result.stderr
