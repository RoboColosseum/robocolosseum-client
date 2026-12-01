"""The local operator page runs the terminal flow behind forms."""
import json
import threading
import time
import urllib.request

import pytest

from colosseum_client import evaluation as e
from colosseum_client import rover_ui
from colosseum_client.navigation import ROVER_TYPE
from colosseum_client.robot_config import RobotClientConfig


def config(tmp_path, **settings):
    return RobotClientConfig(url='ws://localhost', token='t', cameras={'front_image': 'front'}, robot_type=ROVER_TYPE,
                             control_hz=10, evaluation_dir=str(tmp_path), adapter_config={'link': 'simulated', **settings})


@pytest.fixture
def page(tmp_path):
    server, operator = rover_ui.serve(config(tmp_path), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_address[1]}'
    def call(path, body=None):
        request = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'}, method='POST' if body is not None else 'GET')
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
    yield operator, call
    operator.release_manual()
    server.shutdown()
    server.server_close()
    e.ask = lambda prompt, options=None: input(prompt)
    e.INTERRUPT.clear()
    from colosseum_client.robots.earth_rover import use_shared_link
    use_shared_link(None)


def wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def state(call):
    return json.loads(call('/api/state')[1])


def connect(call, bot='frodobot-x'):
    assert json.loads(call('/api/connect', {'bot': bot})[1])['ok']
    assert wait_until(lambda: state(call)['link_phase'] == 'connected')


def test_prompts_become_forms_and_answers_flow_back(page, monkeypatch):
    operator, call = page
    monkeypatch.setattr(operator, 'router_ok', lambda: True)
    seen = {}
    def fake_run(cfg, **kwargs):
        seen['bot'] = cfg.adapter_config.get('bot_slug')
        seen['mission'] = cfg.adapter_config.get('mission_slug')
        seen['track'] = kwargs.get('track')
        print('Missions on the bot:')
        seen['choice'] = e.ask('Select mission number: ', options=[('1', 'courtyard-loop'), ('2', 'plaza')])
        seen['free'] = e.ask('Feedback (optional): ')
        print('Evaluation result submitted.')
    monkeypatch.setattr(e, 'run_evaluation', fake_run)
    status, body = call('/api/start', {'bot': 'frodobot-x', 'mission': 'plaza', 'checkpoint': '', 'track': 'open', 'execute': False})
    assert status == 200 and json.loads(body)['ok']
    assert wait_until(lambda: state(call)['pending'] is not None)
    current = state(call)
    assert current['running'] and current['pending']['prompt'] == 'Select mission number:'
    assert current['pending']['options'] == [{'value': '1', 'label': 'courtyard-loop'}, {'value': '2', 'label': 'plaza'}]
    assert 'Missions on the bot:' in current['log']
    assert call('/api/start', {'bot': 'x'})[0] == 409  # one session at a time
    assert json.loads(call('/api/answer', {'value': '2'})[1])['ok']
    assert wait_until(lambda: (state(call)['pending'] or {}).get('prompt') == 'Feedback (optional):')
    assert state(call)['pending']['options'] is None
    call('/api/answer', {'value': 'smooth run'})
    assert wait_until(lambda: state(call)['phase'] == 'finished')
    assert seen == {'bot': 'frodobot-x', 'mission': 'plaza', 'track': 'open', 'choice': '2', 'free': 'smooth run'}
    assert json.loads(call('/api/answer', {'value': 'late'})[1])['ok'] is False


def test_stop_abort_frame_and_results(page, monkeypatch, tmp_path):
    operator, call = page
    monkeypatch.setattr(operator, 'router_ok', lambda: True)
    def fake_run(cfg, **kwargs):
        e.ask('press Enter to start', options=[('', 'Start trial')])
    monkeypatch.setattr(e, 'run_evaluation', fake_run)
    call('/api/start', {'bot': 'frodobot-x'})
    assert wait_until(lambda: state(call)['pending'] is not None)
    assert json.loads(call('/api/abort', {})[1])['ok'] and e.INTERRUPT.is_set()
    e.INTERRUPT.clear()
    call('/api/stop', {})
    assert wait_until(lambda: state(call)['phase'] == 'stopped')
    assert call('/frame.jpg')[0] == 404
    status, body = call('/open')
    assert status == 200 and b'Earth Rover operator' in body
    manifest = tmp_path / 'FT-1' / 'manifest.json'
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({'assignment': {'id': 'FT-1', 'track': 'fine-tuning', 'task': {'instruction': 'Go', 'goal': {'mission_slug': 'plaza'}}},
                                    'outcomes': {'trial': {'success': True, 'partial_success': 1.0}}, 'submitted': True,
                                    'datasets_uploaded': {'run_1': True}}))
    results = state(call)['results']
    assert results[0]['id'] == 'FT-1' and results[0]['submitted'] and results[0]['uploaded'] == ['run_1']


def test_missions_endpoint_uses_the_backend_session(page, monkeypatch):
    operator, call = page
    class Session:
        def missions(self): return [{'slug': 'loop', 'type': 'checkpoints'}]
        def checkpoints(self, slug): return [{'sequence': 1, 'latitude': '1', 'longitude': '2'}]
        def close(self): pass
    monkeypatch.setattr(e, 'rover_session', lambda cfg: Session() if cfg.adapter_config['bot_slug'] == 'frodobot-x' else None)
    assert json.loads(call('/api/missions?bot=frodobot-x')[1])['missions'][0]['checkpoints'][0]['sequence'] == 1
    assert 'note' in json.loads(call('/api/missions?bot=other')[1])
    assert 'error' in json.loads(call('/api/missions')[1])


def test_terminal_prompts_still_read_stdin(monkeypatch):
    monkeypatch.setattr('builtins.input', lambda prompt: 'y')
    assert e.yes_no('Continue?') is True
    monkeypatch.setattr('builtins.input', lambda prompt: '3')
    assert e.rover_score('trial') == {'success': False, 'partial_success': 0.75}


def test_connect_first_then_the_trial_rides_on_the_shared_link(page, monkeypatch):
    operator, call = page
    monkeypatch.setattr(operator, 'router_ok', lambda: True)
    assert call('/api/connect', {'bot': ''})[0] == 409
    connect(call)
    current = state(call)
    assert current['connected'] and current['mission'] is None and current['telemetry']['battery'] == 100
    status, body = call('/frame.jpg')
    assert status == 200 and body[:2] == b'\xff\xd8'
    assert call('/api/connect', {'bot': 'frodobot-x'})[0] == 409  # already connected
    assert call('/api/start', {'bot': 'other'})[0] == 409  # another rover needs a disconnect first
    preview = operator.link
    seen = {}
    def fake_run(cfg, **kwargs):
        from colosseum_client.robots import earth_rover_mini_plus as rover
        robot = rover.EarthRoverMiniPlusRobot(cfg)
        robot.prepare_for_task({'goal': {'type': 'gps', 'latitude': 1.0, 'longitude': 2.0, 'mission_slug': 'plaza'}})
        seen['same_link'] = robot.link is preview
        seen['mission'] = preview.mission_slug
        robot.get_observation()
        robot.close()
        seen['after'] = (preview.started, preview.mission_slug, preview.stops)
    monkeypatch.setattr(e, 'run_evaluation', fake_run)
    assert json.loads(call('/api/start', {'bot': 'frodobot-x', 'mission': 'plaza'})[1])['ok']
    assert wait_until(lambda: state(call)['phase'] == 'finished')
    assert seen['same_link'] and seen['mission'] == 'plaza'
    assert seen['after'][0] is True and seen['after'][1] is None and seen['after'][2] >= 1
    assert state(call)['connected']  # the preview survives the trial
    assert json.loads(call('/api/disconnect', {})[1])['ok']
    assert preview.closed and state(call)['link_phase'] == 'disconnected'


def test_start_explains_an_unreachable_router(page, monkeypatch):
    operator, call = page
    monkeypatch.setattr(e, 'run_evaluation', lambda cfg, **kwargs: None)
    status, body = call('/api/start', {'bot': 'frodobot-x'})
    assert status == 409 and 'not reachable' in json.loads(body)['error'] and 'start-router.sh' in json.loads(body)['error']


def test_manual_drive_streams_while_held_and_sends_one_zero_on_release(page):
    operator, call = page
    assert call('/api/drive', {'linear': 0.5, 'angular': 0})[0] == 409  # not connected
    assert call('/api/halt', {})[0] == 409
    connect(call)
    link = operator.link
    current = state(call)
    assert current['manual'] and not current['trial'] and current['lamp'] == 0 and current['drive'] == [0, 0]
    assert call('/api/drive', {'linear': 2, 'angular': 0})[0] == 409
    assert call('/api/drive', {'linear': 'fast', 'angular': 0})[0] == 409
    for _ in range(3):  # the page re-sends the held command at 10 Hz
        assert json.loads(call('/api/drive', {'linear': 0.5, 'angular': -0.2})[1])['ok']
        time.sleep(0.1)
    assert wait_until(lambda: sum(1 for sent in link.sent if sent[:2] == (0.5, -0.2)) >= 3)
    assert {sent[2] for sent in link.sent} == {operator.manual.ident}  # a single sender thread
    assert state(call)['drive'] == [0.5, -0.2]
    assert json.loads(call('/api/drive', {'linear': 0, 'angular': 0})[1])['ok']
    assert wait_until(lambda: link.sent and link.sent[-1][:2] == (0.0, 0.0))
    count = len(link.sent)
    time.sleep(0.35)
    assert len(link.sent) == count  # exactly one zero, then silence
    data = json.loads(call('/api/lamp', {'on': True})[1])
    assert data['lamp'] == 1 and link.lamp == 1 and state(call)['lamp'] == 1
    assert wait_until(lambda: len(link.sent) == count + 1)  # one command carries the lamp bit
    assert json.loads(call('/api/halt', {})[1]) == {'ok': True, 'aborting': False}
    assert link.stops == 1 and link.sent[-1][:2] == (0.0, 0.0)


def test_manual_drive_watchdog_zeros_when_the_page_goes_silent(page, monkeypatch):
    operator, call = page
    monkeypatch.setattr(rover_ui, 'MANUAL_TTL_S', 0.2)
    connect(call)
    link = operator.link
    assert json.loads(call('/api/drive', {'linear': 0.4, 'angular': 0})[1])['ok']
    assert wait_until(lambda: link.sent and link.sent[-1][:2] == (0.4, 0.0))
    assert wait_until(lambda: link.sent[-1][:2] == (0.0, 0.0), timeout=1.5)
    assert operator.manual.expiries == 1
    count = len(link.sent)
    time.sleep(0.3)
    assert len(link.sent) == count


def test_a_trial_claims_the_link_and_manual_drive_resumes_after_it(page):
    operator, call = page
    connect(call)
    link = operator.link
    assert json.loads(call('/api/drive', {'linear': 0.3, 'angular': 0.1})[1])['ok']
    assert wait_until(lambda: link.sent and link.sent[-1][:2] == (0.3, 0.1))
    manual = operator.manual
    from colosseum_client.robots import earth_rover_mini_plus as rover
    robot = rover.EarthRoverMiniPlusRobot(operator.config)  # claims the shared link: manual driving ends with a zero
    assert not manual.is_alive() and link.sent[-1][:2] == (0.0, 0.0)
    assert call('/api/drive', {'linear': 0.3, 'angular': 0})[0] == 409
    assert call('/api/lamp', {'on': True})[0] == 409
    current = state(call)
    assert current['trial'] and not current['manual'] and current['goal'] is None
    robot.prepare_for_task({'goal': {'type': 'gps', 'latitude': -34.9, 'longitude': -57.9}})
    assert state(call)['goal'] == {'latitude': -34.9, 'longitude': -57.9}
    assert json.loads(call('/api/halt', {})[1]) == {'ok': True, 'aborting': True} and e.INTERRUPT.is_set()
    robot.close()
    current = state(call)
    assert current['manual'] and not current['trial'] and current['goal'] is None
    assert json.loads(call('/api/drive', {'linear': 0.2, 'angular': 0})[1])['ok']
    assert wait_until(lambda: link.sent[-1][:2] == (0.2, 0.0))
    assert json.loads(call('/api/disconnect', {})[1])['ok']
    assert link.sent[-1][:2] == (0.0, 0.0) and not operator.manual


def test_static_files_are_served_from_the_package(page):
    _, call = page
    status, body = call('/static/leaflet/leaflet.js')
    assert status == 200 and b'Leaflet 1.9.4' in body
    assert call('/static/leaflet/leaflet.css')[0] == 200
    assert call('/static/leaflet/images/marker-icon.png')[0] == 200
    assert call('/static/operator.js')[0] == 200
    assert call('/static/vendor/AgoraRTC_N-4.24.2.js')[0] == 200  # the SDK's Agora web client, shared with the link
    assert call('/static/vendor/rover.html')[0] == 200
    assert call('/static/vendor/../browser.py')[0] == 404
    assert call('/static/../rover_ui.py')[0] == 404
    assert call('/static/')[0] == 404
    status, body = call('/open')
    assert b'/static/operator.js' in body and b'id="map"' in body and b'data-dir="forward"' in body
    assert b'id="front-player"' in body and b'AgoraRTC_N-4.24.2.js' in body


def test_state_carries_the_spectator_identity_for_the_page_to_play_video(page):
    operator, call = page
    connect(call)
    assert state(call)['video'] is None  # the simulator issues no spectator token: the page falls back to snapshots
    operator.link.spectator = lambda: {'appid': 'app', 'channel': 'ride_bot_x', 'uid': 421, 'rtcToken': 'rtc-spectator'}
    assert state(call)['video'] == {'appid': 'app', 'channel': 'ride_bot_x', 'uid': 421, 'rtcToken': 'rtc-spectator'}


def test_diagnostics_and_events_reach_the_page(page):
    operator, call = page
    assert state(call)['diagnostics'] is None
    connect(call)
    s = state(call)
    assert s['link_live'] and s['diagnostics']['transport'] == 'simulated'
    assert s['diagnostics']['rtm']['publishers'] == [1000, 1001] and 'front_image' in s['diagnostics']['frames']
    assert any('Connected to frodobot-x' in line for line in s['events'])
    status, body = call('/api/diagnostics')
    dump = json.loads(body)
    assert status == 200 and dump['bot'] == 'frodobot-x' and dump['diagnostics']['started'] and dump['events']
    call('/api/disconnect', {})
    assert any(line.endswith('Disconnected from the rover') for line in state(call)['events'])
    assert state(call)['diagnostics'] is None


def test_open_track_questions_are_classified_for_the_comparison_steps():
    cases = {
        'Instruction:': ('instruction', None), 'Scene / setup:': ('scene', None),
        '\nA: restore the scene to its initial setup, then press Enter to start.': ('restore', 'A'),
        'B: restore the scene to its initial setup, then press Enter to start.': ('restore', 'B'),
        'Confirm this physical trial may initialize the robot and start (y/n):': ('confirm', None),
        'B navigation score (0-4):': ('score', 'B'), 'trial navigation score (0-4):': ('score', 'trial'),
        'Task difficulty (1-10; 1 easiest, 10 hardest):': ('difficulty', None),
        'Preference (A/B/tie):': ('preference', None), 'Feedback (optional):': ('feedback', None),
        'Continue with the next evaluation? (y/n):': ('continue', None), 'Bot slug:': (None, None)}
    for prompt, expected in cases.items():
        assert rover_ui.classify_prompt(prompt) == expected, prompt


def test_open_track_comparison_follows_each_side(page, monkeypatch, tmp_path):
    """Not blind: each side's model, path, time and result reach the page, then the answers, then the upload."""
    operator, call = page
    monkeypatch.setattr(operator, 'router_ok', lambda: True)
    monkeypatch.setattr(rover_ui, 'PATH_SAMPLE_S', 0.01)
    position = {'fix': None}
    monkeypatch.setattr(operator, '_fix', lambda: position['fix'])
    goal = {'type': 'gps', 'latitude': 30.4826832, 'longitude': 114.3026047, 'mission_slug': 'mission-1', 'checkpoint': 2}
    folder = tmp_path / 'ev_1'

    def trial(side, model, points, ending):
        e.ask(f'\n{side}: restore the scene to its initial setup, then press Enter to start.', options=[('', 'Start trial')])
        host = 'api.anthropic.com' if model.startswith('claude') else 'api.openai.com'
        print(f'Prepared model: https://{host}/v1@rover-v2 (base_velocity).')
        position['fix'] = points[0]
        operator._claimed()
        (folder / f'run_{side}').mkdir()
        (folder / f'run_{side}' / 'policy.json').write_text(json.dumps({'run_id': f'run_{side}', 'model': {'name': model}}))
        for point in points[1:]:
            time.sleep(0.05)
            position['fix'] = point
        time.sleep(0.05)
        print(ending)
        operator._released()
        e.ask(f'{side} navigation score (0-4): ', options=[(str(n), str(n)) for n in range(5)])

    def fake_run(cfg, **kwargs):
        e.ask('Instruction: ')
        e.ask('Scene / setup: ')
        folder.mkdir()
        (folder / 'manifest.json').write_text(json.dumps({'assignment': {
            'id': 'ev_1', 'track': 'open', 'task': {'instruction': 'Drive to checkpoint 2', 'goal': goal},
            'runs': [{'id': 'run_A', 'side': 'A'}, {'id': 'run_B', 'side': 'B'}]}}))
        route = [[30.4824371, 114.3026428], [30.4825271, 114.3026428], [30.4826171, 114.3026428]]
        trial('A', 'claude-opus-5-5', route, 'Policy declared the task done; its stop command was executed.')
        e.ask('Task difficulty (1-10; 1 easiest, 10 hardest): ')
        trial('B', 'gpt-6.2-astra', route[:2], 'Trial reached its 300s navigation timeout.')
        e.ask('Preference (A/B/tie): ', options=[('A', 'A'), ('B', 'B'), ('tie', 'Tie')])
        e.ask('Feedback (optional): ')
        print('Evaluation result submitted.')
        print('Uploading dataset 3/7: meta/info.json')
        e.ask('Continue with the next evaluation? (y/n): ', options=[('y', 'Yes'), ('n', 'No')])

    monkeypatch.setattr(e, 'run_evaluation', fake_run)
    assert json.loads(call('/api/start', {'bot': 'frodobot-x', 'mission': 'mission-1', 'checkpoint': '2', 'track': 'open'})[1])['ok']

    def answer_when(kind, value, side=None):
        assert wait_until(lambda: (state(call)['pending'] or {}).get('kind') == kind, timeout=5), kind
        current = state(call)
        assert current['pending']['side'] == side and current['session_track'] == 'open'
        call('/api/answer', {'value': value})
        return current

    answer_when('instruction', 'Drive to checkpoint 2 and stop there.')
    answer_when('scene', 'Wuhan plaza')
    answer_when('restore', '', 'A')
    current = answer_when('score', '4', 'A')
    a = current['comparison']['sides']['A']
    assert a['model'] == 'claude-opus-5-5' and a['provider'] == 'Anthropic' and a['outcome'] == 'policy stopped'
    assert a['start'] == [30.4824371, 114.3026428] and a['end'] == [30.4826171, 114.3026428] and len(a['path']) == 3
    assert 19 < a['driven_m'] < 21 and 8 < a['goal_m'] < 8.5 and a['seconds'] > 0  # 7.3 m north, 3.7 m west
    answer_when('difficulty', '3')
    answer_when('restore', '', 'B')
    current = answer_when('score', '2', 'B')
    b = current['comparison']['sides']['B']
    assert b['model'] == 'gpt-6.2-astra' and b['outcome'] == 'time limit' and len(b['path']) == 2
    current = answer_when('preference', 'A')
    comparison = current['comparison']
    assert comparison['sides']['A']['score'] == 4 and comparison['sides']['B']['score'] == 2
    assert comparison['instruction'] == 'Drive to checkpoint 2 and stop there.' and comparison['scene'] == 'Wuhan plaza'
    assert comparison['difficulty'] == 3 and comparison['assignment'] == 'ev_1' and comparison['destination'] == goal
    answer_when('feedback', 'A stopped at the edge of the radius.')
    current = answer_when('continue', 'n')
    comparison = current['comparison']
    assert comparison['preference'] == 'A' and comparison['feedback'] == 'A stopped at the edge of the radius.'
    assert comparison['submitted'] and comparison['upload'] == '3/7'
    assert wait_until(lambda: state(call)['phase'] == 'finished')


def test_a_fine_tune_session_has_no_comparison(page, monkeypatch):
    operator, call = page
    monkeypatch.setattr(operator, 'router_ok', lambda: True)
    monkeypatch.setattr(e, 'run_evaluation', lambda cfg, **kwargs: e.ask('trial navigation score (0-4): ', options=[('4', '4')]))
    call('/api/start', {'bot': 'frodobot-x', 'track': 'fine-tuning'})
    assert wait_until(lambda: state(call)['pending'] is not None)
    current = state(call)
    assert current['session_track'] == 'fine-tuning' and current['comparison'] is None
    assert current['pending']['kind'] == 'score' and current['pending']['side'] == 'trial'
    call('/api/answer', {'value': '4'})
    assert wait_until(lambda: state(call)['phase'] == 'finished')


# --- one page per track, and the Router / Policy Server pasted on the page -------------------------------

def test_the_landing_page_links_both_track_pages(page):
    operator, call = page
    status, body = call('/')
    assert status == 200 and b'Earth Rover operator' in body
    assert b'href="/open"' in body and b'href="/fine-tuning"' in body


@pytest.mark.parametrize('path,track,title', [('/open', 'open', b'Open track'),
                                              ('/fine-tuning', 'fine-tuning', b'Fine-tune track')])
def test_each_track_has_its_own_page(page, path, track, title):
    operator, call = page
    status, body = call(path)
    assert status == 200
    assert f'data-track="{track}"'.encode() in body and title in body
    assert f'<input type="hidden" id="track" value="{track}">'.encode() in body
    for marker in (b'id="routerUrl"', b'id="policyUrl"', b'id="applyEndpoints"', b'id="map"', b'data-dir="forward"',
                   b'id="front-player"', b'/static/operator.js', b'AgoraRTC_N-4.24.2.js'):
        assert marker in body, marker
    # Both pages offer the switch to the other track.
    assert b'href="/open"' in body and b'href="/fine-tuning"' in body


def test_fine_tune_redirects_and_unknown_pages_are_404(page):
    import http.client
    operator, call = page
    port = int(state_url_port(call))
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    connection.request('GET', '/fine-tune')
    response = connection.getresponse()
    assert response.status == 302 and response.getheader('Location') == '/fine-tuning'
    response.read()
    connection.close()
    assert call('/no-such-page')[0] == 404


def state_url_port(call):
    """The test server's port, read back from the closure of the page fixture's call()."""
    for cell in call.__closure__ or ():
        value = cell.cell_contents
        if isinstance(value, str) and value.startswith('http://127.0.0.1:'):
            return value.rsplit(':', 1)[1]
    raise AssertionError('no base URL in call()')


@pytest.mark.parametrize('pasted,expected', [
    ('https://robocolosseum-api.onrender.com/admin/overview', 'wss://robocolosseum-api.onrender.com'),
    ('http://10.0.0.5:8443', 'ws://10.0.0.5:8443'),
    ('robocolosseum-api.onrender.com', 'wss://robocolosseum-api.onrender.com'),
    ('wss://router.example.com/ws', 'wss://router.example.com/ws'),
    ('  wss://router.example.com/  ', 'wss://router.example.com'),
])
def test_router_url_accepts_what_the_operator_pastes(pasted, expected):
    assert rover_ui.router_url(pasted) == expected


@pytest.mark.parametrize('pasted', ['', '   ', 'ftp://router.example.com'])
def test_router_url_rejects_empty_or_other_schemes(pasted):
    with pytest.raises(ValueError):
        rover_ui.router_url(pasted)


@pytest.mark.parametrize('pasted,expected', [
    ('', ''), ('  ', ''),
    ('127.0.0.1:8010', 'ws://127.0.0.1:8010'),
    ('http://localhost:8010', 'ws://localhost:8010'),
    ('wss://policy.example.com/agent', 'wss://policy.example.com/agent'),
])
def test_policy_server_url_is_optional(pasted, expected):
    assert rover_ui.policy_server_url(pasted) == expected


def test_load_env_file_keeps_existing_variables_and_never_needs_quotes(tmp_path, monkeypatch):
    for name in ('RC_TEST_OPENAI', 'RC_TEST_ANTHROPIC', 'RC_TEST_SDK', 'RC_TEST_PRESET'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('RC_TEST_PRESET', 'from-shell')
    env = tmp_path / '.env'
    env.write_text('# operator keys\n\nRC_TEST_OPENAI=sk-one\nexport RC_TEST_ANTHROPIC="sk-two"\n'
                   "RC_TEST_SDK='sdk-three'\nRC_TEST_PRESET=from-file\nnot a variable\n")
    loaded = rover_ui.load_env_file(env)
    assert sorted(loaded) == ['RC_TEST_ANTHROPIC', 'RC_TEST_OPENAI', 'RC_TEST_SDK']
    import os
    assert os.environ['RC_TEST_OPENAI'] == 'sk-one' and os.environ['RC_TEST_ANTHROPIC'] == 'sk-two'
    assert os.environ['RC_TEST_SDK'] == 'sdk-three' and os.environ['RC_TEST_PRESET'] == 'from-shell'
    assert rover_ui.load_env_file(tmp_path / 'missing.env') == []


@pytest.mark.parametrize('token,expected', [('', False), (None, False), ('REPLACE_WITH_CLIENT_TOKEN', False),
                                            ('ct_live_123', True)])
def test_client_token_set(token, expected):
    assert rover_ui.client_token_set(token) is expected


def test_endpoints_are_set_from_the_page_and_shown_in_state(page):
    operator, call = page
    current = state(call)['endpoints']
    assert current['router_url'] == 'ws://localhost' and current['client_token'] is True
    status, body = call('/api/endpoints', {'router': 'https://robocolosseum-api.onrender.com/admin',
                                           'policy': '127.0.0.1:8010'})
    data = json.loads(body)
    assert status == 200
    assert data['router_url'] == 'wss://robocolosseum-api.onrender.com'
    assert data['api_url'] == 'https://robocolosseum-api.onrender.com'
    assert data['policy_server_url'] == 'ws://127.0.0.1:8010'
    assert set(data) >= {'router_url', 'api_url', 'policy_server_url', 'client_token', 'llm_providers'}
    shown = state(call)
    assert shown['endpoints']['router_url'] == 'wss://robocolosseum-api.onrender.com'
    assert shown['api_url'] == 'https://robocolosseum-api.onrender.com'
    assert operator.config.url == 'wss://robocolosseum-api.onrender.com'
    # Clearing the Policy Server goes back to remote inference.
    data = json.loads(call('/api/endpoints', {'router': 'wss://robocolosseum-api.onrender.com', 'policy': ''})[1])
    assert data['policy_server_url'] == ''


def test_endpoints_refuse_a_bad_url_or_a_running_session(page, monkeypatch):
    operator, call = page
    status, body = call('/api/endpoints', {'router': 'ftp://nowhere', 'policy': ''})
    assert status == 409 and json.loads(body)['error']
    assert operator.config.url == 'ws://localhost'
    monkeypatch.setattr(operator, 'running', lambda: True)
    status, body = call('/api/endpoints', {'router': 'https://robocolosseum-api.onrender.com', 'policy': ''})
    assert status == 409 and 'Stop the session' in json.loads(body)['error']
    assert operator.config.url == 'ws://localhost'


def test_start_refuses_an_unknown_track_and_a_missing_client_token(page, monkeypatch):
    operator, call = page
    monkeypatch.setattr(operator, 'router_ok', lambda: True)
    monkeypatch.setattr(e, 'run_evaluation', lambda cfg, **kwargs: None)
    with pytest.raises(ValueError):
        operator.start(bot='frodobot-x', track='fine-tune')
    status, body = call('/api/start', {'bot': 'frodobot-x', 'track': 'sprint'})
    assert status == 409 and 'track' in json.loads(body)['error']
    from dataclasses import replace
    operator.config = replace(operator.config, token='REPLACE_WITH_CLIENT_TOKEN')
    with pytest.raises(RuntimeError, match='client token'):
        operator.start(bot='frodobot-x', track='open')
    assert not operator.running()


def test_the_open_page_sends_the_typed_instruction_without_asking(page, monkeypatch):
    operator, call = page
    monkeypatch.setattr(operator, 'router_ok', lambda: True)
    seen = []
    monkeypatch.setattr(e, 'run_evaluation', lambda cfg, **kwargs: seen.append((cfg.instruction, cfg.scene, kwargs['track'])))
    body = call('/open')[1]
    assert b'id="instruction"' in body and b'id="scene"' in body and b'Write the instruction' in body
    assert b'id="instruction"' not in call('/fine-tuning')[1]
    call('/api/start', {'bot': 'frodobot-x', 'track': 'open', 'instruction': '  Drive to the tree and stop next to it. ',
                        'scene': 'Courtyard'})
    assert wait_until(lambda: state(call)['phase'] == 'finished')
    assert seen == [('Drive to the tree and stop next to it.', 'Courtyard', 'open')]
    assert state(call)['comparison']['instruction'] == 'Drive to the tree and stop next to it.'
    assert operator.config.instruction == ''  # the typed instruction is per session, not saved in the config
    call('/api/start', {'bot': 'frodobot-x', 'track': 'fine-tuning', 'instruction': 'ignored'})
    assert wait_until(lambda: len(seen) == 2 and state(call)['phase'] == 'finished')
    assert seen[1][0] == '' and seen[1][2] == 'fine-tuning'
