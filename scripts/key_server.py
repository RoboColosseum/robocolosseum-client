"""What the eval GUI needs to know when the Policy Server fetches LLM keys from a central key server.

With a `key_server` section in the Policy Server config, the Policy Server discards the key the Client
sends and fetches its own at the start of each trial. The Client then only names the providers it can
serve, so that the Router assigns their models. A provider without an enabled key is not named, so none
of its models is assigned. The Policy Server's key_status command says which are enabled; it fetches no key.
"""
import json
import shutil
import subprocess

from colosseum_client.llm_credentials import API_URLS, OPENROUTER_PROVIDERS, model_provider

PLACEHOLDER = 'from-key-server'  # sent in place of a key; the Policy Server discards it
STATUS = {'enabled': 'enabled', 'paused': 'paused on the key server', 'no_key': 'no key on the key server'}


def enabled(raw):
    return isinstance(raw, dict) and 'key_server' in raw


def model_status(server_dir, server_config, timeout=45):
    """(models, error): each configured LLM's {'provider', 'status'}, asked from the key server just now."""
    command = [shutil.which('uv') or 'uv', 'run', '--no-sync', 'python', '-m',
               'colosseum_policy_server.key_status', '--config', str(server_config)]
    try:
        done = subprocess.run(command, cwd=server_dir, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return {}, 'the key server check took too long'
    except OSError as exc:
        return {}, f'could not run the key server check ({type(exc).__name__})'
    if 'No module named colosseum_policy_server.key_status' in done.stderr:
        return {}, 'update the Policy Server: it cannot say which keys are enabled'
    try:
        reply = json.loads(done.stdout.strip().splitlines()[-1])
        if 'error' in reply:
            return {}, str(reply['error'])
        return {str(name): {'provider': str(m['provider']), 'status': str(m['status'])}
                for name, m in reply['models'].items()}, ''
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        return {}, 'the key server check gave no usable answer'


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


def left_out(models):
    """The models that the Router will not be offered."""
    names, providers = _names(models), offered(models)
    return [name for name in models if names[name] not in providers]
