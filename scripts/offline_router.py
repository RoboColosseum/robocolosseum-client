"""Offline mode: a stand-in for the Router when the rig has no internet.

It picks two different local policies at random from the Policy Server config, as the Router would,
and answers the client's Router calls on this computer. Nothing is sent anywhere: the eval stays in
evaluation_dir under an ev_offline_ ID, with the policy behind each side in offline.json. Cloud LLM
policies are left out because they need the internet, unless INCLUDE_LLM is set (Eval Station
--offline-llms): then the Policy Server's LLM policies whose provider has a Client API key are picked
too. That is how policies the Router does not register, such as the harness-bench harnesses
(<llm>-show-harness, <llm>-uni-agent, <llm>-amp1-basic on YAM; <llm>-orah on SO-101), are evaluated
A/B on this rig; their model calls still need the internet. With HARNESS_ONLY (Eval Station
--harness) only those harness policies are picked, never a VLA or another LLM policy. Any Router call
this stand-in does not know (results, video or dataset uploads) raises instead of going out.
"""
import asyncio
import json
import itertools
import random
import re
import secrets
from pathlib import Path

import yaml

import colosseum_client.evaluation as ev
import colosseum_client.local_policy as lp
from colosseum_client.llm_credentials import OPENROUTER_PROVIDERS, model_provider
from colosseum_client.local_protocol import decode_control, encode_control

PREFIX = 'ev_offline_'
STATE = 'offline.json'
ACTION_DIMS = {'yam': 14, 'so101': 6, 'bi_so101': 12}  # joint_position action size, as in evaluation.run_trial
ACTIVE = False  # set by the caller before run_evaluation: new evals (and their API) go offline
INCLUDE_LLM = False  # also pick the Policy Server's LLM policies (they call their APIs over the internet)
HARNESS_ONLY = False  # pick only robot agent harnesses (Eval Station --harness)
#: Model-name suffixes the Policy Server's harness backend serves (<llm><suffix>).
HARNESS_SUFFIXES = ('-show-harness', '-uni-agent', '-amp1-basic', '-orah')
RealEvalAPI = ev.EvalAPI


def is_offline(eval_id):
    return bool(eval_id) and eval_id.startswith(PREFIX)


def is_harness(name):
    """Whether a Policy Server model name is a robot agent harness, such as claude-fable-5-2-orah."""
    return any(name.endswith(suffix) and len(name) > len(suffix) for suffix in HARNESS_SUFFIXES)


def llm_runnable(name, keys):
    """Whether an LLM policy can run with these Client keys (provider -> key), as local_preparation picks them."""
    provider = model_provider(name)
    return bool(provider) and bool(keys.get(provider) or (provider in OPENROUTER_PROVIDERS and keys.get('openrouter')))


def policies(server_config, config, keys=None):
    """(name, model) for each local policy that fits this robot, model as the Router would send it.

    LLM policies are included only with INCLUDE_LLM, and only those whose provider has a key in ``keys``
    (provider -> key; default: the config's llm_api_keys). With HARNESS_ONLY only harness policies are,
    and only Claude ones (the Anthropic key is the only one counted).
    """
    raw = yaml.safe_load(Path(server_config).read_text())
    keys = config.llm_api_keys if keys is None else keys
    if HARNESS_ONLY:  # the Harness Eval Station runs Claude harnesses on the Anthropic API key only
        keys = {'anthropic': keys['anthropic']} if keys.get('anthropic') else {}
    out = []
    for m in raw.get('models') or []:
        llm = m.get('model_type', 'vla') == 'llm'
        if HARNESS_ONLY and not (llm and is_harness(str(m.get('name', '')))):
            continue
        if m.get('model_type', 'vla') not in ('vla', 'llm') or (llm and not ((INCLUDE_LLM or HARNESS_ONLY) and llm_runnable(m['name'], keys))):
            continue
        # Any control_hz: each run is paced at its own model's rate.
        if m.get('action_space') != 'joint_position' or int(m.get('action_dim', 0)) != ACTION_DIMS.get(config.robot_type):
            continue
        model = {k: m[k] for k in ('url', 'revision', 'action_space', 'action_dim', 'control_hz', 'max_horizon')}
        # An LLM is identified by its name, as the Router's typed LLM descriptor carries it.
        out.append((m['name'], model | ({'model_type': 'llm', 'name': m['name']} if llm else {'subfolder': ''})))
    return out


def load_state(folder):
    return json.loads((folder / STATE).read_text())


def save_state(folder, state):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / (STATE + '.tmp')
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(folder / STATE)


def assignment(folder):
    state = load_state(folder)
    a = state['assignment']
    return {**a, 'runs': [{**r, 'state': 'finished' if r['id'] in state['finished'] else r['state']}
                          for r in a['runs']]}


def finished_runs(root):
    """Policy name -> runs it finished, over the offline evals in root."""
    counts = {}
    for path in Path(root).glob(PREFIX + '*/' + STATE):
        try:
            state = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for run_id in state.get('finished', []):
            name = state.get('policies', {}).get(run_id, {}).get('name')
            if name:
                counts[name] = counts.get(name, 0) + 1
    return counts


def least_tested_pair(choices, root):
    """The pair whose policies have finished the fewest runs (ties at random), so every one gets tried."""
    counts = finished_runs(root)
    pairs = list(itertools.combinations(choices, 2))
    random.shuffle(pairs)
    pair = list(min(pairs, key=lambda p: (max(counts.get(n, 0) for n, _ in p), sum(counts.get(n, 0) for n, _ in p))))
    random.shuffle(pair)  # which one is A stays random
    return pair


class OfflineAPI:
    """EvalAPI for offline evals: answers from local files and never opens a connection."""
    def __init__(self, config, server_config):
        self.config = config
        self.root = Path(config.evaluation_dir).resolve()
        self.server_config = server_config

    def request(self, method, path, body=None):
        if (method, path) == ('POST', '/reset'):
            return {}  # offline evals never close the Router's pending one
        if (method, path) == ('POST', '/next'):
            return self.next(body)
        m = re.fullmatch(r'/assignments/(\w+)', path)
        if method == 'GET' and m and is_offline(m.group(1)) and (self.root / m.group(1) / STATE).exists():
            return assignment(self.root / m.group(1))
        raise RuntimeError(f'Offline mode: {method} {path} needs the Router; nothing was sent')

    def upload(self, *a, **k):
        raise RuntimeError('Offline mode: nothing is uploaded')

    upload_dataset = upload

    def close(self):
        pass

    def next(self, body):
        if body['track'] != 'open' or body['inference_mode'] != 'local':
            raise RuntimeError('Offline mode runs Open evals with the local Policy Server only')
        choices = policies(self.server_config, self.config)
        if len(choices) < 2:
            if HARNESS_ONLY:
                raise ev.NoAssignment('No pair available: the Policy Server config needs two Claude harness '
                                      'policies (claude-*-show-harness, -uni-agent, -amp1-basic or -orah) for '
                                      'this robot, and the Anthropic API key')
            raise ev.NoAssignment('No pair available offline: the Policy Server config needs two local policies'
                                  + (' (LLM policies count only with their provider\'s API key)' if INCLUDE_LLM else ''))
        # The Harness Eval Station is for checking that every harness runs: least-tested pair first.
        picked = least_tested_pair(choices, self.root) if HARNESS_ONLY else random.sample(choices, 2)
        eid = PREFIX + secrets.token_hex(12)
        runs = [{'id': 'run_' + secrets.token_hex(16), 'side': side, 'state': 'assigned', 'plans': 0} for side in 'AB']
        a = {'id': eid, 'robot_id': body['robot_id'], 'track': 'open',
             'task': {'id': '', 'robot_id': body['robot_id'], 'instruction': body['instruction'],
                      'setup': body['scene'], 'success_criteria': 'Operator A/B preference',
                      'partial_success_criteria': '0 = no progress; 100 = complete',
                      'max_steps': body['max_steps'], 'cameras': body['cameras']},
             'scene': body['scene'], 'evaluator': body['evaluator'], 'inference_mode': 'local',
             'institution': body['institution'], 'test': body['test'], 'recording': body['recording'],
             'state': 'pending', 'runs': runs, 'result': None, 'offline': True}
        save_state(self.root / eid, {'assignment': a, 'finished': [],
                                     'policies': {r['id']: {'name': name, 'model': model}
                                                  for r, (name, model) in zip(runs, picked)}})
        if HARNESS_ONLY:
            print(f'Offline: picked the 2 least-tested of {len(choices)} harness policies.', flush=True)
        else:
            print(f'Offline: picked 2 of {len(choices)} local policies at random.', flush=True)
        return a


class Control:
    """The Router's end of a run's control socket: prepare, then acknowledge start, heartbeats and finish."""
    REPLY = {'heartbeat': 'heartbeat', 'finish': 'finished'}

    def __init__(self, folder, run_id):
        self.folder, self.run_id = folder, run_id
        state = load_state(folder)
        self.replies = asyncio.Queue()
        self.replies.put_nowait({'type': 'prepare', 'protocol_version': 1, 'run_id': run_id,
                                 'preparation_id': 'prep_' + secrets.token_hex(8), 'test': state['assignment']['test'],
                                 'model': state['policies'][run_id]['model'], 'task': state['assignment']['task']})

    async def recv(self):
        return encode_control(await self.replies.get())

    async def send(self, raw):
        msg = decode_control(raw)
        kind = msg.get('type')
        if kind == 'ready':
            reply = {'type': 'started', 'run_id': self.run_id}
        elif kind in self.REPLY:
            reply = {**msg, 'type': self.REPLY[kind]}
            if kind == 'finish':
                state = load_state(self.folder)
                state['finished'] = sorted(set(state['finished']) | {self.run_id})
                save_state(self.folder, state)
        else:
            reply = {'type': 'error', 'run_id': self.run_id, 'code': 'OFFLINE', 'message': f'unexpected {kind}'}
        self.replies.put_nowait(reply)

    async def close(self):
        pass


def install(evaluation_dir, server_config):
    """Route offline evals to the stand-in; online evals keep the real Router."""
    root = Path(evaluation_dir).resolve()
    ev.EvalAPI = lambda config: OfflineAPI(config, server_config) if ACTIVE else RealEvalAPI(config)
    real_connect = lp.connect

    def connect(url, *a, **k):
        # Control sockets of offline runs end here; the Policy Server connection is the real one.
        m = re.search(r'/api/eval/runs/(run_\w+)/local$', url)
        folder = m and next((f.parent for f in root.glob(PREFIX + '*/' + STATE)
                             if m.group(1) in load_state(f.parent)['policies']), None)
        if folder:
            return asyncio.sleep(0, Control(folder, m.group(1)))
        return real_connect(url, *a, **k)
    lp.connect = connect
