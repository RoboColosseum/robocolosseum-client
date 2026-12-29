"""Eval GUI: which API keys the configured models need, online and offline, without a key server."""
import importlib
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

CONTRACT = {'url': 'https://example.invalid/m', 'revision': 'rig-v1', 'action_space': 'joint_position',
            'action_dim': 14, 'control_hz': 30, 'max_horizon': 30}
VLA = {**CONTRACT, 'name': 'molmoact2-yam', 'model_type': 'vla'}
VLA2 = {**CONTRACT, 'name': 'pi05-yam'}
DREAM = {**CONTRACT, 'name': 'dream-1', 'model_type': 'vla', 'backend_options': {'backend': 'dreamlabs'}}
GPT = {**CONTRACT, 'name': 'gpt-6-astra', 'model_type': 'llm', 'url': 'https://api.openai.com/v1'}
GEMINI = {**CONTRACT, 'name': 'gemini-4-hydrogen', 'model_type': 'llm'}
KIMI = {**CONTRACT, 'name': 'kimi-k3.1-pro', 'model_type': 'llm', 'backend_options': {'llm_endpoint': 'openrouter'}}
KIMI_DIRECT = {**CONTRACT, 'name': 'kimi-k3.1-pro', 'model_type': 'llm'}
DEEPSEEK = {**CONTRACT, 'name': 'deepseek-v4.1-flash-1017', 'model_type': 'llm'}


@pytest.fixture
def gui(tmp_path, monkeypatch):
    if sys.version_info < (3, 12):
        pytest.skip('Existing review_evals.py uses Python 3.12 f-string syntax')
    for name in ('fastapi', 'uvicorn'):
        pytest.importorskip(name, reason='The GUI is an optional extra')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('eval_gui')
    for _, var in module.PROVIDERS.values():
        monkeypatch.setenv(var, '')  # save_keys exports them; undone after the test
    monkeypatch.delenv('DREAM_API_URL', raising=False)
    monkeypatch.setattr(module, 'S', module.State())
    monkeypatch.setattr(module, 'KEYS', {})
    monkeypatch.setattr(module, 'KEY_OK', set())
    monkeypatch.setattr(module, 'KEY_SERVER', {})
    monkeypatch.setattr(module, 'CLAUDE_LOGIN', [False])
    monkeypatch.setattr(module, 'OFFLINE', [False])
    monkeypatch.setattr(module, 'DREAM_CREDENTIALS', tmp_path / 'dreamlabs/credentials')
    monkeypatch.setattr(module, 'CONFIG', SimpleNamespace(robot_type='yam', offline_policies=()), raising=False)
    monkeypatch.setattr(module, 'ARGS', SimpleNamespace(server_dir=tmp_path, server_config='runtime.yaml',
                                                        llm_keys=tmp_path / 'local/llm-keys.env'), raising=False)
    monkeypatch.setattr(module, 'verify_key', lambda provider, key: (True, 'works'))
    monkeypatch.setattr(module, 'claude_login', lambda: (True, 'works'))
    return module


def write_models(gui, *models, **sections):
    (gui.ARGS.server_dir / gui.ARGS.server_config).write_text(yaml.safe_dump({'models': list(models), **sections}))


def go_offline(gui, *names):
    gui.OFFLINE[0] = True
    gui.CONFIG.offline_policies = names


def checked(gui):
    gui.check_keys()
    return gui.S.checks['keys']['status'], gui.S.checks['keys']['detail']


# ---- which keys are needed
@pytest.mark.parametrize('models, needed', [
    ([VLA], set()), ([VLA, GEMINI, DREAM], {'google', 'dream'}), ([KIMI], {'openrouter'}),
    ([DEEPSEEK], {'openrouter'}), ([KIMI_DIRECT], set())])  # a Moonshot key has no row here
def test_needed_providers_follow_the_policy_server_config(gui, models, needed):
    write_models(gui, *models)
    assert gui.needed_providers() == needed


def test_every_key_is_needed_when_the_config_cannot_be_read(gui):
    assert gui.needed_providers() == set(gui.PROVIDERS)


def test_dream_only_config_needs_its_key_without_offering_llms(gui):
    write_models(gui, VLA, DREAM)
    assert not gui.llm_policies()  # Dream-1 runs as a VLA: the Router is offered no LLM keys
    assert gui.needed_providers() == {'dream'}


def test_only_keys_a_configured_model_needs_can_fail_the_check(gui):
    write_models(gui, VLA, GEMINI, DREAM)
    gui.KEYS['google'] = 'g'
    status, detail = checked(gui)
    assert status == 'fail' and 'Dream-1 key missing' in detail and 'OpenAI' not in detail and 'OpenRouter' not in detail
    gui.KEYS['dream'] = 'd'
    assert checked(gui)[0] == 'ok'
    assert gui.trial_credentials()[0] == {'google': 'g'}  # the Dream key is never sent by the Client


def test_openrouter_key_is_required_only_for_a_model_that_uses_it(gui):
    gui.KEYS['openai'] = 'o'
    write_models(gui, GPT)
    assert checked(gui)[0] == 'ok'
    write_models(gui, GPT, KIMI)
    status, detail = checked(gui)
    assert status == 'fail' and 'OpenRouter' in detail
    gui.KEYS['openrouter'] = 'r'
    assert checked(gui)[0] == 'ok'


def test_vla_only_config_says_when_claude_cannot_write_feedback(gui, monkeypatch):
    write_models(gui, VLA)
    status, detail = checked(gui)
    assert status == 'ok' and detail.endswith('review feedback.')
    monkeypatch.setattr(gui, 'claude_login', lambda: (False, 'Claude Code CLI not found'))
    status, detail = checked(gui)
    assert status == 'ok' and detail.endswith('once a key or login works.')


# ---- offline: only the policies offline mode can pick
def test_offline_vlas_need_no_key(gui, monkeypatch):
    monkeypatch.setattr(gui, 'verify_key', lambda *a: pytest.fail('a key was checked'))
    write_models(gui, VLA, VLA2, GPT, DREAM)
    go_offline(gui, VLA['name'], VLA2['name'])
    assert checked(gui)[0] == 'ok' and gui.S.keys == []
    assert not gui.llm_policies()


def test_offline_needs_the_keys_of_the_listed_models_only(gui):
    write_models(gui, VLA, GPT, GEMINI, DREAM)
    go_offline(gui, VLA['name'], GPT['name'])
    assert gui.needed_providers() == {'openai'}
    status, detail = checked(gui)
    assert status == 'fail' and 'OpenAI' in detail and 'Gemini' not in detail
    gui.KEYS['openai'] = 'o'
    assert checked(gui)[0] == 'ok'


def test_offline_router_check_names_absent_models(gui):
    write_models(gui, VLA, VLA2, GPT)
    go_offline(gui, VLA['name'], GPT['name'], 'typo')
    gui.check_router()
    assert gui.S.checks['router']['status'] == 'fail' and 'typo' in gui.S.checks['router']['detail']
    go_offline(gui, VLA['name'], GPT['name'])
    gui.check_router()
    assert gui.S.checks['router']['status'] == 'ok'


def test_a_relay_key_stays_with_the_relay_when_its_model_is_not_picked_offline(gui):
    write_models(gui, VLA, VLA2, {**GPT, 'url': 'https://relay.example.test'})
    go_offline(gui, VLA['name'], VLA2['name'])
    assert gui.relay_url('openai') == 'https://relay.example.test/v1'


# ---- offline with a key server
def central(gui, monkeypatch, *listed, **status):
    write_models(gui, VLA, GPT, GEMINI, key_server={'url': 'http://keys.example.test'})
    go_offline(gui, *listed)
    models = {GPT['name']: {'provider': 'openai', 'status': status['gpt']},
              GEMINI['name']: {'provider': 'google', 'status': status['gemini']}}
    monkeypatch.setattr(gui.key_server, 'model_status', lambda *a: (models, None, ''))


def record(gui, monkeypatch):
    asked = []
    gui.CONFIG.__dict__.update(scene='', evaluator='', max_trial_steps=5)
    monkeypatch.setattr(gui, 'replace', lambda config, **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(gui.offline, 'ACTIVE', False)
    monkeypatch.setattr(gui.record_evals, 'record', lambda config, **kw: asked.append(config) or 'ev')
    assert gui.HW.acquire(blocking=False)
    gui.record_thread({})
    assert gui.HW.acquire(blocking=False)  # the cameras and arms are free again
    gui.HW.release()
    return asked


def test_offline_ignores_the_key_server_status_of_models_it_cannot_pick(gui, monkeypatch):
    central(gui, monkeypatch, VLA['name'], GPT['name'], gpt='enabled', gemini='paused')
    assert checked(gui)[0] == 'ok'
    assert record(gui, monkeypatch)[0].llm_api_keys == {'openai': 'from-key-server'}


def test_offline_does_not_start_with_a_paused_key(gui, monkeypatch):
    gui.KEYS['google'] = 'local-key'  # never replaces a paused key
    central(gui, monkeypatch, GPT['name'], GEMINI['name'], gpt='enabled', gemini='paused')
    status, detail = checked(gui)
    assert status == 'fail' and GEMINI['name'] in detail
    assert record(gui, monkeypatch) == [] and gui.S.run['phase'] == 'error'


# ---- saving
def test_save_keys_writes_gemini_and_the_dream_sdk_credentials(gui):
    creds = gui.DREAM_CREDENTIALS
    creds.parent.mkdir()
    creds.write_text('DREAM_API_URL=https://platform.example.test\nDREAM_API_KEY=old\n')
    gui.save_keys({'google': ' g-key ', 'dream': 'd-key', 'openai': ''})
    saved = gui.source_env(gui.ARGS.llm_keys)
    assert saved['GEMINI_API_KEY'] == 'g-key' and saved['DREAM_API_KEY'] == 'd-key'
    assert 'OPENAI_API_KEY' not in saved  # an empty box keeps (here: leaves out) that key
    assert creds.read_text().splitlines() == ['DREAM_API_URL=https://platform.example.test', 'DREAM_API_KEY=d-key']
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (creds, gui.ARGS.llm_keys))
    assert gui.dream_platform_url() == 'https://platform.example.test'


def test_dream_credentials_are_untouched_when_no_dream_key_is_entered(gui):
    gui.save_keys({'google': 'g-key', 'dream': ''})
    assert not gui.DREAM_CREDENTIALS.exists()
