"""BYOK credentials stay on the Client -> Policy Server connection."""
import ipaddress
import json
import os
from collections.abc import Mapping
from urllib.parse import urlsplit

API_URLS = {
    'openai': 'https://api.openai.com/v1',
    'xai': 'https://api.x.ai/v1',
    'anthropic': 'https://api.anthropic.com/v1',
    'google': 'https://generativelanguage.googleapis.com/v1beta',
    # Qwen (Alibaba Model Studio) and Kimi (Moonshot AI): international endpoints. A China-region
    # key works only on the China endpoint, which the Policy Server selects (api_base_url).
    'alibaba': 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1',
    'moonshot': 'https://api.moonshot.ai/v1',
    # OpenRouter: DeepSeek runs only here, pinned to DeepSeek's own servers (Policy Server llm_endpoint: openrouter).
    'openrouter': 'https://openrouter.ai/api/v1',
}
# Assigned model name prefix -> the provider whose key that model uses.
MODEL_PROVIDERS = {'gpt-': 'openai', 'grok-': 'xai', 'claude-': 'anthropic', 'gemini-': 'google',
                   'qwen': 'alibaba', 'kimi-': 'moonshot', 'deepseek-': 'openrouter'}
# Optional openrouter key: DeepSeek, and Qwen and Kimi through OpenRouter (Policy Server llm_endpoint:
# openrouter). It is offered to the Router as all of these; an alibaba or moonshot key comes first.
OPENROUTER_PROVIDERS = ('openrouter', 'alibaba', 'moonshot')
# Providers the Router's POST /api/eval/next accepts in llm_providers, each with its API_URLS
# entry in llm_api_urls (its schema, checked 2026-12-09). The Router rejects the whole request
# with 422 if either list holds anything else, so a provider missing here is never offered.
ROUTER_PROVIDERS = ('openai', 'xai', 'anthropic', 'google', 'alibaba', 'moonshot', 'openrouter')
# Robot agent harnesses, served by the Policy Server's harness backend as <llm>-<harness>
# (for example claude-fable-5-2-show-harness). Each calls its model's API itself, so it
# needs the provider's API key: a Claude Code login does not run it.
HARNESS_SUFFIXES = ('-show-harness', '-uni-agent', '-amp1-basic', '-orah')
# A harness may think for minutes before a move, so its inference deadline is at least this.
HARNESS_DEADLINE_MS = 600000


def is_harness_model(name):
    """Whether an assigned LLM model name is a robot agent harness."""
    return isinstance(name, str) and name.endswith(HARNESS_SUFFIXES)


def model_provider(name):
    """The llm_api_keys provider for an LLM model name, or None."""
    return next((provider for prefix, provider in MODEL_PROVIDERS.items()
                 if name.startswith(prefix)), None)


def resolve_keys(value):
    if not isinstance(value, Mapping) or set(value) - API_URLS.keys():
        raise ValueError('llm_api_keys must map openai, xai, anthropic, google, alibaba, moonshot, or openrouter '
                         'to a key or env:VARIABLE')
    result = {}
    for provider, key in value.items():
        if not isinstance(key, str):
            raise ValueError('llm_api_keys values must be strings')
        if key.startswith('env:'):
            key = os.environ.get(key[4:], '')
        if key.strip():
            result[provider] = key.strip()
    return result


def require_secure_policy_url(url):
    parsed = urlsplit(url)
    try:
        loopback = ipaddress.ip_address(parsed.hostname or '').is_loopback
    except ValueError:
        loopback = parsed.hostname == 'localhost'
    if parsed.scheme != 'wss' and not (parsed.scheme == 'ws' and loopback):
        raise ValueError('LLM keys require wss:// or a loopback ws:// SSH tunnel to Policy Server')


def local_preparation(preparation, keys, policy_url, *, account_logins=None,
                      use_local_action_contract=False):
    """Carry only the assigned model's local authentication; preserve Router identity."""
    model = preparation['model']
    if model.get('model_type', 'vla') != 'llm':
        return preparation
    require_secure_policy_url(policy_url)
    provider = model_provider(model.get('name', ''))
    harness = is_harness_model(model.get('name'))
    # A harness needs the API key itself, so a configured Claude Code login is not used for it.
    logins = {} if harness else (account_logins or {})
    options = {'use_local_action_contract': True} if use_local_action_contract else {}
    if provider == 'anthropic' and logins.get('anthropic') == 'claude-code':
        options['auth_method'] = 'claude-code'
        return {**preparation, 'message': json.dumps({'client_options': options})}
    key = keys.get(provider) or (keys.get('openrouter') if provider in OPENROUTER_PROVIDERS else None)
    account = logins.get(provider)
    if account == 'claude-code' and provider == 'anthropic':
        return {**preparation, 'llm_auth': 'claude-code'}
    if not key and harness:
        raise ValueError(f"Assigned agent harness {model.get('name')} needs the {provider} API key in "
                         'llm_api_keys; an account login cannot run a harness')
    if not key:
        raise ValueError('Assigned LLM has no matching Client API key')
    result = {**preparation, 'api_key': key}
    if options:
        result['message'] = json.dumps({'client_options': options})
    return result
