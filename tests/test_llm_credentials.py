"""Cloud keys only travel from Client to Policy Server."""
import json
import httpx
import pytest
from colosseum_client.llm_credentials import local_preparation
from colosseum_client.robot_config import RobotClientConfig
from colosseum_client.local_protocol import encode_control, decode_control


def config(**kw):
    return RobotClientConfig(url='wss://router.example', token='client-token', cameras={},
                             policy_server_url='ws://127.0.0.1:8000', **kw)


def test_env_resolution_repr_and_missing_key(monkeypatch):
    monkeypatch.setenv('TEST_XAI_KEY', 'secret-key')
    monkeypatch.delenv('TEST_MISSING_KEY', raising=False)
    cfg = config(llm_api_keys={'xai': 'env:TEST_XAI_KEY', 'openai': 'env:TEST_MISSING_KEY'})
    assert cfg.llm_api_keys == {'xai': 'secret-key'}
    assert cfg.llm_api_urls == ['https://api.x.ai/v1']
    assert 'secret-key' not in repr(cfg)
    assert config().llm_api_urls == []


def test_rejects_cleartext_remote_key_transport():
    with pytest.raises(ValueError, match='wss'):
        RobotClientConfig(url='wss://router.example', token='token', cameras={},
            policy_server_url='ws://192.168.1.2:8000', llm_api_keys={'xai': 'secret'})


def test_only_selected_key_in_local_protobuf():
    original = dict(type='prepare', run_id='run', model=dict(model_type='llm',
        name='grok-4.7', url='https://api.x.ai/v1', revision='rig-v1',
        action_space='joint_position', action_dim=8, control_hz=15, max_horizon=150))
    prepared = local_preparation(original, {'xai': 'xai-secret', 'openai': 'openai-secret'}, 'wss://policy.example')
    decoded = decode_control(encode_control(prepared))
    assert decoded['api_key'] == 'xai-secret'
    assert 'api_key' not in original and 'openai-secret' not in json.dumps(decoded)
    assert decoded['model']['name'] == 'grok-4.7'
    with pytest.raises(ValueError, match='no matching'):
        local_preparation(original, {'openai': 'other'}, 'wss://policy.example')
    vla = {'model': {'url': 'https://huggingface.co/org/model'}}
    assert local_preparation(vla, {'xai': 'secret'}, 'ws://remote.example') == vla


def test_router_request_contains_only_capability_urls():
    from colosseum_client.evaluation import EvalAPI
    cfg = config(llm_api_keys={'xai': 'unique-secret-key'})
    seen = []
    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={})
    api = EvalAPI(cfg)
    api.client.close()
    api.client = httpx.Client(base_url='https://router.example', transport=httpx.MockTransport(handler))
    try:
        api.request('POST', '/next', {'inference_mode': 'local'})
    finally:
        api.client.close()
    assert seen == [{'inference_mode': 'local', 'llm_api_urls': ['https://api.x.ai/v1'], 'llm_providers': ['xai']}]
    assert 'secret' not in json.dumps(seen)


def test_yaml_loading(tmp_path, monkeypatch):
    monkeypatch.setenv('TEST_XAI_KEY', 'secret')
    path = tmp_path/'robot.yaml'
    path.write_text('url: wss://router.example\ntoken: test\ntest: true\npolicy_server_url: ws://localhost:8000\nllm_api_keys:\n  xai: env:TEST_XAI_KEY\n')
    assert RobotClientConfig.from_yaml(path).llm_api_keys == {'xai': 'secret'}

@pytest.mark.parametrize('name,provider', [('gpt-6-astra','openai'), ('grok-4.7','xai'), ('claude-opus-5-5','anthropic'),
                                           ('gemini-4-hydrogen','google'), ('qwen4-max','alibaba'),
                                           ('kimi-k3.1-pro','moonshot')])
def test_shared_relay_selects_key_by_model_name(name, provider):
    keys = {'openai':'gpt-secret', 'xai':'grok-secret', 'anthropic':'claude-secret', 'google':'gemini-secret',
            'alibaba':'qwen-secret', 'moonshot':'kimi-secret'}
    prepare = {'model': {'model_type':'llm', 'name':name, 'url':'https://api.yhlxj.ai/v1'}}
    actual = local_preparation(prepare, keys, 'ws://localhost:8000')
    assert actual['api_key'] == keys[provider]
    assert 'api_key' not in prepare
    with pytest.raises(ValueError, match='no matching'):
        local_preparation(prepare, {k:v for k,v in keys.items() if k != provider}, 'ws://localhost:8000')


def test_gemini_key_is_offered_to_router_with_its_registered_url(monkeypatch):
    # The Router's /next accepts google only with exactly this url (its schema); anything else is a 422.
    monkeypatch.setenv('TEST_GEMINI_KEY', 'gemini-secret')
    cfg = config(llm_api_keys={'google': 'env:TEST_GEMINI_KEY'})
    assert cfg.llm_api_keys == {'google': 'gemini-secret'}
    assert cfg.llm_providers == ['google'] and cfg.llm_api_urls == ['https://generativelanguage.googleapis.com/v1beta']
    cfg = config(llm_api_keys={'xai': 'xai-secret', 'google': 'gemini-secret'})
    assert cfg.llm_providers == ['xai', 'google']
    assert cfg.llm_api_urls == ['https://api.x.ai/v1', 'https://generativelanguage.googleapis.com/v1beta']
    with pytest.raises(ValueError, match='google'):
        config(llm_api_keys={'gemini': 'secret'})


def test_claude_account_advertises_provider_without_sending_api_key():
    cfg = config(llm_account_logins={'anthropic': 'claude-code'})
    assert cfg.llm_providers == ['anthropic']
    assert cfg.llm_api_urls == ['https://api.anthropic.com/v1']
    preparation = {'type': 'prepare', 'run_id': 'run',
                   'model': {'model_type': 'llm', 'name': 'claude-opus-5-5',
                              'url': 'https://api.anthropic.com/v1'}}
    actual = decode_control(encode_control(local_preparation(
        preparation, cfg.llm_api_keys, cfg.policy_server_url,
        account_logins=cfg.llm_account_logins)))
    assert json.loads(actual['message'])['client_options']['auth_method'] == 'claude-code'
    assert 'api_key' not in actual
    with pytest.raises(ValueError, match='Choose an API key'):
        config(llm_api_keys={'anthropic': 'key'},
               llm_account_logins={'anthropic': 'claude-code'})


def test_claude_account_login_is_declared_without_api_key():
    cfg = config(llm_api_keys={'openai': 'openai-secret', 'xai': 'xai-secret'},
                 llm_account_logins={'anthropic': 'claude-code'})
    assert cfg.llm_providers == ['openai', 'xai', 'anthropic']
    assert cfg.llm_api_urls == [
        'https://api.openai.com/v1', 'https://api.x.ai/v1', 'https://api.anthropic.com/v1']
    prepare = {'model': {'model_type': 'llm', 'name': 'claude-opus-5-5',
                         'url': 'https://relay.example/v1'}}
    actual = local_preparation(prepare, cfg.llm_api_keys, cfg.policy_server_url,
                               account_logins=cfg.llm_account_logins)
    assert json.loads(actual['message'])['client_options']['auth_method'] == 'claude-code'
    assert 'api_key' not in actual
    assert actual['model'] == prepare['model']


def test_account_login_must_not_overlap_key():
    with pytest.raises(ValueError, match='Choose an API key'):
        config(llm_api_keys={'anthropic': 'secret'},
               llm_account_logins={'anthropic': 'claude-code'})


def test_qwen_and_kimi_keys_are_offered_to_the_router(monkeypatch):
    monkeypatch.setenv('TEST_DASHSCOPE_KEY', 'qwen-secret')
    cfg = config(llm_api_keys={'alibaba': 'env:TEST_DASHSCOPE_KEY', 'moonshot': 'kimi-secret'})
    assert cfg.llm_providers == ['alibaba', 'moonshot']
    assert cfg.llm_api_urls == ['https://dashscope-intl.aliyuncs.com/compatible-mode/v1',
                                'https://api.moonshot.ai/v1']
    assert 'secret' not in repr(cfg)


def test_unknown_provider_is_refused():
    # DeepSeek has no direct key: it runs only through OpenRouter.
    with pytest.raises(ValueError, match='moonshot, or openrouter'):
        config(llm_api_keys={'deepseek': 'secret'})


def test_openrouter_key_is_offered_for_deepseek_qwen_and_kimi():
    cfg = config(llm_api_keys={'openrouter': 'sk-or-secret'})
    assert cfg.llm_providers == ['openrouter', 'alibaba', 'moonshot']
    assert cfg.llm_api_urls == ['https://openrouter.ai/api/v1',
                                'https://dashscope-intl.aliyuncs.com/compatible-mode/v1',
                                'https://api.moonshot.ai/v1']
    assert 'secret' not in repr(cfg)
    # Every provider at once: the Router's /next takes up to 7 of each.
    every = config(llm_api_keys={p: 'secret' for p in ('openai', 'xai', 'anthropic', 'google', 'alibaba',
                                                        'moonshot', 'openrouter')})
    assert len(every.llm_providers) == len(every.llm_api_urls) == 7


def test_deepseek_uses_only_the_openrouter_key():
    prepare = {'model': {'model_type': 'llm', 'name': 'deepseek-v4.1-flash-1017',
                         'url': 'https://openrouter.ai/api/v1'}}
    actual = local_preparation(prepare, {'moonshot': 'kimi-secret', 'openrouter': 'sk-or-secret'},
                               'ws://localhost:8000')
    assert actual['api_key'] == 'sk-or-secret'
    with pytest.raises(ValueError, match='no matching'):
        local_preparation(prepare, {'openai': 'gpt-secret', 'alibaba': 'qwen-secret', 'moonshot': 'kimi-secret'},
                          'ws://localhost:8000')


def test_direct_qwen_key_comes_before_openrouter():
    prepare = {'model': {'model_type': 'llm', 'name': 'qwen4-35b-a3b',
                         'url': 'https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1'}}
    both = {'alibaba': 'qwen-secret', 'openrouter': 'sk-or-secret'}
    assert local_preparation(prepare, both, 'ws://localhost:8000')['api_key'] == 'qwen-secret'
    assert local_preparation(prepare, {'openrouter': 'sk-or-secret'}, 'ws://localhost:8000')['api_key'] == 'sk-or-secret'
