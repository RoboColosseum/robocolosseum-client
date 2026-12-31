"""What the eval GUI needs to know when the Policy Server fetches LLM keys from a central key server.

With a `key_server` section in the Policy Server config, the Policy Server fetches a key at the start of each
trial. The Client then only names the providers it can serve, so that the Router assigns their models. Where the
key server has no key, or cannot be reached, a working key on this station is offered instead. A paused key is
not replaced: pausing takes a provider out of evaluations. A provider without any usable key is not named, so
none of its models is assigned.

The Policy Server's key_status command asks the key server for its providers. It holds this station's secret for
the encrypted exchange; no key is fetched. Only the review feedback, which the eval GUI writes itself, fetches a
key (`fetch_key`), through the Policy Server's own key client.
"""
import json
import shutil
import subprocess

from colosseum_client.llm_credentials import API_URLS, OPENROUTER_PROVIDERS, model_provider

PLACEHOLDER = 'from-key-server'  # sent in place of a key; the Policy Server never uses it
STATUS = {'enabled': 'enabled', 'paused': 'paused on the key server', 'no_key': 'no key on the key server',
          'unreachable': 'key server not reachable'}
LOCAL = ('no_key', 'unreachable')  # statuses for which this station's own key is used

# Run in the Policy Server's environment, which has the key client. The key is only written to the pipe.
FETCH_KEY = '''
import asyncio, json, sys
from colosseum_policy_server.key_client import LOCAL_KEY_CODES, KeyServerError, fetch_key
from colosseum_policy_server.local_runtime import RuntimeConfig
path, provider, model, run_id = sys.argv[1:]
try:
    config = RuntimeConfig.from_yaml(path).key_server
    result = {'key': asyncio.run(fetch_key(config, provider=provider, model=model, run_id=run_id))}
except KeyServerError as exc:
    result = {'error': str(exc), 'local': exc.code in LOCAL_KEY_CODES}
except (OSError, ValueError) as exc:
    result = {'error': str(exc), 'local': False}
print(json.dumps(result))
'''


def enabled(raw):
    return isinstance(raw, dict) and 'key_server' in raw


def model_status(server_dir, server_config, timeout=45):
    """(models, vla, error): each configured LLM's {'provider', 'status'}, and the status of each provider a VLA
    takes its key from (Dream-1's dream, Macrocosm's macrocosm_yam; none when the Policy Server is too old to say),
    asked from the key server just now. Both can come with an error."""
    command = [shutil.which('uv') or 'uv', 'run', '--no-sync', 'python', '-m',
               'colosseum_policy_server.key_status', '--config', str(server_config)]
    try:
        done = subprocess.run(command, cwd=server_dir, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return {}, {}, 'the key server check took too long'
    except OSError as exc:
        return {}, {}, f'could not run the key server check ({type(exc).__name__})'
    if 'No module named colosseum_policy_server.key_status' in done.stderr:
        return {}, {}, 'update the Policy Server: it cannot say which keys are enabled'
    try:
        reply = json.loads(done.stdout.strip().splitlines()[-1])
        error = str(reply.get('error', ''))
        models = {str(name): {'provider': str(m['provider']), 'status': str(m['status'])}
                  for name, m in (reply.get('models', {}) if error else reply['models']).items()}
        vla = {str(m['provider']): str(m['status']) for m in reply.get('vla_models', {}).values()}
        return models, vla, error
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        return {}, {}, 'the key server check gave no usable answer'


def fetch_key(server_dir, server_config, provider, model, run_id, timeout=45):
    """(key, error, local): a provider's key from the key server, or why there is none and whether this station's
    own key may be used instead (not when the key is paused or the station is refused)."""
    command = [shutil.which('uv') or 'uv', 'run', '--no-sync', 'python', '-c', FETCH_KEY,
               str(server_config), provider, model, run_id]
    try:
        done = subprocess.run(command, cwd=server_dir, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
        reply = json.loads(done.stdout.strip().splitlines()[-1])
        return str(reply.get('key', '')), str(reply.get('error', '')), bool(reply.get('local'))
    except subprocess.TimeoutExpired:
        return '', 'the key server took too long', True
    except OSError as exc:
        return '', f'could not ask the key server ({type(exc).__name__})', True
    except (IndexError, TypeError, ValueError, AttributeError):
        return '', 'the key server request gave no usable answer', False


def _names(models):
    """model -> the provider name the Router is offered for it (None for a model of no known provider)."""
    own = {name: model_provider(name) for name in models}
    return {name: p if p is None or p in API_URLS else 'openrouter' for name, p in own.items()}


def offered(models):
    """Providers to name to the Router. It assigns by provider, so one that also covers a model without an
    enabled key is left out."""
    names = _names(models)
    blocked = {model_provider(name) for name, m in models.items() if m['status'] != 'enabled'}
    result = dict.fromkeys(names[name] for name, m in models.items()
                           if m['status'] == 'enabled' and names[name] and model_provider(name) not in blocked)
    if blocked & set(OPENROUTER_PROVIDERS):  # naming openrouter would offer all of these
        result.pop('openrouter', None)
    return list(result)


def with_local(models, keys):
    """The models with those that one of these keys (provider -> key) can serve marked as enabled."""
    return {name: {**m, 'status': 'enabled'} if m['status'] in LOCAL and m['provider'] in keys else m
            for name, m in models.items()}


def credentials(models, keys):
    """What to send per offered provider: this station's key where the key server has none, else a placeholder."""
    names, usable = _names(models), with_local(models, keys)
    local = {names[name]: keys[m['provider']] for name, m in models.items()
             if m['status'] in LOCAL and m['provider'] in keys}
    return {provider: local.get(provider, PLACEHOLDER) for provider in offered(usable)}


def left_out(models):
    """The models that the Router will not be offered."""
    names, providers = _names(models), offered(models)
    return [name for name in models if names[name] not in providers]
