"""What the eval GUI needs to know when the Policy Server fetches LLM keys from a central key server.

With a `key_server` section in the Policy Server config, the Policy Server discards the key the Client
sends and fetches its own at the start of each trial. The Client then only names the providers it can
serve, so that the Router assigns their models. No key is fetched here: the key server records each one it sends.
"""
import os
import socket
import stat
from pathlib import Path
from urllib.parse import urlsplit

from colosseum_client.llm_credentials import API_URLS, model_provider

PLACEHOLDER = 'from-key-server'  # sent in place of a key; the Policy Server discards it


def enabled(raw):
    return isinstance(raw, dict) and 'key_server' in raw


def providers(raw):
    """(offered, fetched) provider names for the config's LLMs. They differ for a model that runs through
    OpenRouter: the Router knows a Kimi model as moonshot, but the key fetched is OpenRouter's."""
    options = (raw.get('backend') or {}).get('options') or {}
    offered, fetched = [], []
    for m in raw.get('models') or []:
        own = model_provider(str(m.get('name', '')))
        if m.get('model_type', 'vla') != 'llm' or own is None:
            continue
        settings = {**options, **(options.get('llm') or {}), **(m.get('backend_options') or {})}
        fetched.append('openrouter' if settings.get('llm_endpoint') == 'openrouter' else own)
        offered.append(own if own in API_URLS else 'openrouter')
    return list(dict.fromkeys(offered)), list(dict.fromkeys(fetched))


def check(raw, timeout=5):
    """(ok, message): this station's secret is in place and the key server can be reached."""
    config = raw.get('key_server')
    config = config if isinstance(config, dict) else {}
    try:
        path = Path(str(config['secret_file'])).expanduser()
        url = urlsplit(str(config['url']))
        address = (url.hostname or '', url.port or (443 if url.scheme == 'https' else 80))
    except (KeyError, ValueError):
        return False, 'key_server in the Policy Server config needs url, device_id and secret_file'
    try:
        info = path.stat()
        readable = os.access(path, os.R_OK)
    except OSError:
        return False, f'no secret at {path}: add this laptop on the key server first'
    if not readable or stat.S_IMODE(info.st_mode) & 0o077:
        return False, f'{path} must be readable by you only (chmod 600)'
    try:
        socket.create_connection(address, timeout=timeout).close()
    except OSError:
        return False, f'could not reach the key server at {address[0]}:{address[1]}'
    return True, 'fetched when a trial starts'
