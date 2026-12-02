"""Per-model AI drivers for the Earth Rover: the shared stop-and-look loop, each provider's request, the page."""
import base64
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from colosseum_client import rover_ui
from colosseum_client.rover_harness import (ADAPTERS, MODELS, AnthropicHarness, GeminiHarness, OpenAIHarness, base, find,
                                            make_harness)
from colosseum_client.rover_harness import models as registry
from colosseum_client.rover_harness.base import FRONT, REAR, Decision, Harness, HarnessError, HarnessRun, ModelSpec

from test_rover_ui import connect, page, state, wait_until  # noqa: F401  (the page fixture)

FAST = {'settle_s': 0.01, 'frame_wait_s': 0.3}


def needs_sdk(*modules):
    """Skip a provider test when its SDK (the ai-drivers extra) is not installed; CI installs it."""
    for module in modules:
        pytest.importorskip(module, reason='The AI drivers are an optional extra (ai-drivers)')


class FakeRover:
    """Frames stamped when read, telemetry, and a log of the commands and stops it got."""

    def __init__(self, cameras=(FRONT,), stop_ok=True, telemetry=None):
        self.cameras = cameras
        self.stop_ok = stop_ok
        self.commands = []
        self.halts = []
        self.reads = []
        self.state = telemetry if telemetry is not None else {'latitude': 22.5, 'longitude': 114.0, 'heading_deg': 90.0,
                                                               'battery': 43.0}

    def frame(self, camera):
        if camera not in self.cameras:
            return None
        now = time.monotonic()
        self.reads.append((camera, now))
        # the view follows the rover: it changes when the rover moves and stays the same when it does not
        shade = int(round(self.state['latitude'] * 1e6 * 40)) % 200
        pixels = np.full((288, 512, 3), shade, dtype=np.uint8)
        return pixels, now

    def telemetry(self):
        return dict(self.state)

    def command(self, forward, turn):
        self.commands.append((forward, turn, time.monotonic()))
        self.state['latitude'] += 1e-6 * forward
        self.state['heading_deg'] += 10 * turn

    def halt(self):
        self.halts.append(time.monotonic())
        return self.stop_ok


SCRIPTED = ModelSpec(id='scripted-1', label='Scripted', provider='scripted', model='scripted-1', env_key='SCRIPTED_KEY')


class Scripted(Harness):
    """A harness that replies from a script and records what each step sent."""
    provider = 'scripted'

    def __init__(self, replies, spec=SCRIPTED):
        super().__init__(spec, client=object())
        self.replies = list(replies)
        self.requests = []

    def decide(self, system, text, pictures, tools):
        self.requests.append({'system': system, 'text': text, 'pictures': list(pictures), 'tools': tools})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply()
        tool, arguments = reply
        return Decision(tool, arguments, usage={'input_tokens': 100, 'output_tokens': 10})


def drive(forward=0.2, turn=0.0, seconds=0.3, note='Path is clear ahead.'):
    return 'drive', {'forward': forward, 'turn': turn, 'seconds': seconds, 'note': note}


def finish(tool='done', note='Next to the tree.'):
    return tool, {'note': note}


def run(harness, rover, instruction='Drive to the tree.', **options):
    job = HarnessRun(harness, rover, instruction, **{**FAST, **options})
    job.start()
    job.join(timeout=10)
    assert not job.is_alive()
    return job


# --- tools and validation ------------------------------------------------------

def test_tool_schemas_are_strict_on_both_providers():
    specs = base.tool_specs()
    assert [spec['name'] for spec in specs] == ['drive', 'look', 'done', 'give_up']
    for spec in specs:
        schema = spec['parameters']
        assert schema['additionalProperties'] is False and set(schema['required']) == set(schema['properties'])
        assert 'minimum' not in json.dumps(schema) and 'maximum' not in json.dumps(schema)  # strict rejects them
    assert all(tool['strict'] for tool in AnthropicHarness.tools(specs) + OpenAIHarness.tools(specs))
    assert AnthropicHarness.tools(specs)[0]['input_schema'] == specs[0]['parameters']
    assert OpenAIHarness.tools(specs)[0]['type'] == 'function'


def test_validate_checks_ranges_note_and_camera():
    assert base.validate('drive', {'forward': 0.6, 'turn': -0.6, 'seconds': 3, 'note': ' ok '}) == {
        'forward': 0.6, 'turn': -0.6, 'seconds': 3.0, 'note': 'ok'}
    for bad in ({'forward': 0.7}, {'forward': -0.4}, {'turn': 0.9}, {'seconds': 5}, {'seconds': 0.05}, {'forward': True},
                {'note': ' '}):
        with pytest.raises(ValueError):
            base.validate('drive', {'forward': 0.1, 'turn': 0.0, 'seconds': 1.0, 'note': 'n', **bad})
    assert base.validate('look', {'camera': 'rear', 'wait_seconds': 0, 'note': 'n'})['camera'] == 'rear'
    with pytest.raises(ValueError):
        base.validate('look', {'camera': 'left', 'wait_seconds': 0, 'note': 'n'})
    with pytest.raises(ValueError):
        base.validate('teleport', {'note': 'n'})


def test_each_model_has_its_own_hard_coded_model_and_key():
    assert set(ADAPTERS) == {'anthropic', 'openai', 'google'}
    assert [(m.id, m.provider, m.model, m.env_key) for m in MODELS] == [
        ('gemini-4-neon', 'google', 'gemini-4-neon', 'GEMINI_API_KEY'),
        ('claude-fable-5-2', 'anthropic', 'claude-fable-5-2', 'ANTHROPIC_API_KEY'),
        ('gpt-6.2-astra', 'openai', 'gpt-6.2-astra', 'OPENAI_API_KEY'),
        ('gemini-4-hydrogen', 'google', 'gemini-4-hydrogen', 'GEMINI_API_KEY'),
        ('claude-opus-5-5', 'anthropic', 'claude-opus-5-5', 'ANTHROPIC_API_KEY'),
        ('gpt-6-sol', 'openai', 'gpt-6-sol', 'OPENAI_API_KEY')]
    claude, gpt, gemini = (make_harness(find(model_id)) for model_id in ('claude-opus-5-5', 'gpt-6.2-astra', 'gemini-4-hydrogen'))
    assert {type(make_harness(spec)) for spec in MODELS} == {AnthropicHarness, OpenAIHarness, GeminiHarness}
    assert isinstance(claude, AnthropicHarness) and isinstance(gpt, OpenAIHarness) and isinstance(gemini, GeminiHarness)
    assert claude.system_prompt() != gpt.system_prompt()  # each provider adds its own notes


def test_adding_a_model_is_one_spec_and_new_providers_need_an_adapter():
    sonnet = ModelSpec(id='claude-sonnet-5-5', label='Claude Sonnet 5.5', provider='anthropic', model='claude-sonnet-5-5',
                       env_key='ANTHROPIC_API_KEY', effort='medium', notes='Prefer rotating in place to look.')
    models = registry.check(MODELS + (sonnet,))
    harness = make_harness(find('claude-sonnet-5-5', models))
    assert harness.model == 'claude-sonnet-5-5' and harness.system_prompt().endswith('Prefer rotating in place to look.')
    with pytest.raises(ValueError, match='No adapter for provider'):
        registry.check(MODELS + (ModelSpec('grok-5', 'Grok 5', 'x-ai', 'grok-5', 'XAI_API_KEY'),))
    with pytest.raises(ValueError, match='unique'):
        registry.check(MODELS + (MODELS[0],))
    with pytest.raises(ValueError, match='Unknown AI driver'):
        find('gpt-1')
    with pytest.raises(ValueError, match='not openai'):
        OpenAIHarness(MODELS[0])


def test_the_effort_comes_from_the_model_spec():
    needs_sdk('anthropic')
    recorder = Recorder(SimpleNamespace(stop_reason='end_turn', model='m', usage=None, content=[]))
    spec = ModelSpec('claude-x', 'Claude X', 'anthropic', 'claude-x', 'ANTHROPIC_API_KEY', effort='medium')
    AnthropicHarness(spec, client=SimpleNamespace(beta=SimpleNamespace(messages=recorder))).decide('s', 't', [picture()], base.tool_specs())
    assert recorder.calls[0]['model'] == 'claude-x' and recorder.calls[0]['output_config'] == {'effort': 'medium'}


def test_missing_key_is_reported_without_calling_the_api(monkeypatch):
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    spec = find('claude-opus-5-5')
    assert not spec.key_set()
    with pytest.raises(HarnessError, match='ANTHROPIC_API_KEY'):
        make_harness(spec).client


# --- the loop --------------------------------------------------------------------

def test_a_drive_streams_at_10_hz_then_stops_and_the_next_picture_is_taken_after_the_stop():
    harness, rover = Scripted([drive(seconds=0.5), finish()]), FakeRover()
    job = run(harness, rover)
    assert job.outcome == 'done' and job.note == 'Next to the tree.'
    sent = [c for c in rover.commands if c[:2] == (0.2, 0.0)]
    assert 4 <= len(sent) <= 7  # 0.5 s at 10 Hz
    first_halt = rover.halts[0]
    assert first_halt >= sent[-1][2]
    # step 2's picture was read after the stop and the settle
    second = harness.requests[1]
    assert [p.camera for p in second['pictures']] == [FRONT]
    assert any(camera == FRONT and stamp > first_halt for camera, stamp in rover.reads)
    assert 'drive forward +0.20, turn +0.00 for 0.5 s' in second['text'] and 'Path is clear ahead.' in second['text']
    assert 'GPS moved about' in second['text'] or 'compass changed' in second['text']
    assert len(rover.halts) >= 2  # after the move, and the final stop
    assert job.usage == {'input_tokens': 200, 'output_tokens': 20}
    assert job.picture_jpeg()[:2] == b'\xff\xd8'


def test_look_rear_sends_the_rear_camera_next_and_then_front_again():
    harness = Scripted([('look', {'camera': 'both', 'wait_seconds': 0, 'note': 'Check behind.'}), drive(), finish()])
    rover = FakeRover(cameras=(FRONT, REAR))
    run(harness, rover)
    assert [p.camera for p in harness.requests[0]['pictures']] == [FRONT]
    assert [p.camera for p in harness.requests[1]['pictures']] == [FRONT, REAR]
    assert [p.camera for p in harness.requests[2]['pictures']] == [FRONT]
    assert not rover.commands[:1] or rover.commands[0][:2] == (0.2, 0.0)  # look never moved the rover


def test_an_invalid_call_is_sent_back_and_three_in_a_row_stop_the_run():
    harness = Scripted([drive(forward=0.9), finish()])
    job = run(harness, FakeRover())
    assert job.outcome == 'done'
    assert 'was rejected: forward must be between' in harness.requests[1]['text']
    assert any(entry['kind'] == 'reject' for entry in job.log)

    bad = Scripted([lambda: Decision(None, {}, 'Hmm.')] * 3)
    rover = FakeRover()
    job = run(bad, rover)
    assert job.outcome == 'error' and 'no valid tool call' in job.note
    assert rover.halts and not rover.commands


def test_stop_while_thinking_does_not_execute_the_reply():
    gate = threading.Event()
    job_ref = {}

    def slow():
        job_ref['job'].stop('STOP pressed on the page')
        gate.set()
        return Decision('drive', {'forward': 0.3, 'turn': 0.0, 'seconds': 2.0, 'note': 'go'})

    harness, rover = Scripted([slow]), FakeRover()
    job = HarnessRun(harness, rover, 'Drive.', **FAST)
    job_ref['job'] = job
    job.start()
    job.join(timeout=5)
    assert gate.is_set() and job.outcome == 'stopped' and 'STOP pressed' in job.note
    assert rover.commands == [] and rover.halts


def test_the_run_stops_when_the_page_stops_watching():
    harness, rover = Scripted([drive(seconds=2.0), finish()]), FakeRover()
    watching = {'on': True}
    job = HarnessRun(harness, rover, 'Drive.', alive=lambda: watching['on'], **FAST)
    job.start()
    assert wait_until(lambda: rover.commands, 3)
    watching['on'] = False
    job.join(timeout=5)
    assert job.outcome == 'stopped' and 'stopped watching' in job.note
    assert len(rover.commands) < 15 and rover.halts


def test_api_errors_and_unconfirmed_stops_end_the_run():
    rover = FakeRover()
    job = run(Scripted([HarnessError('OpenAI rate limit or quota exhausted (429): stopped.')]), rover)
    assert job.outcome == 'error' and '429' in job.note and rover.halts

    rover = FakeRover(stop_ok=False)
    job = run(Scripted([drive(), finish()]), rover)
    assert job.outcome == 'error' and 'did not confirm the stop' in job.note


def test_limits_end_the_run():
    job = run(Scripted([drive(), drive(), drive()]), FakeRover(), max_steps=2)
    assert job.outcome == 'limit' and job.step == 2


def test_no_front_picture_is_an_error():
    job = run(Scripted([finish()]), FakeRover(cameras=()))
    assert job.outcome == 'error' and 'No front camera picture' in job.note


def test_the_step_text_says_when_there_is_no_gps():
    harness = Scripted([finish()])
    run(harness, FakeRover(telemetry={'latitude': 0.0, 'longitude': 0.0, 'heading_deg': 10.0, 'battery': 40.0}))
    text = harness.requests[0]['text']
    assert 'Instruction from the operator: Drive to the tree.' in text
    assert 'GPS has no fix' in text and 'battery 40%' in text and 'first step' in text


# --- each provider's request -------------------------------------------------------

def picture():
    return base.Picture(FRONT, b'\xff\xd8jpeg', 0.2)


class Recorder:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def test_anthropic_request_and_reply():
    needs_sdk('anthropic')
    block = lambda **kw: SimpleNamespace(**kw)
    response = SimpleNamespace(stop_reason='tool_use', model='claude-opus-5-5', usage=SimpleNamespace(input_tokens=900, output_tokens=40),
                               content=[block(type='thinking', thinking=''), block(type='text', text='Turning to look.'),
                                        block(type='tool_use', name='drive', input={'forward': 0, 'turn': 0.4, 'seconds': 1, 'note': 'n'}, id='t1')])
    recorder = Recorder(response)
    harness = AnthropicHarness(find('claude-opus-5-5'), client=SimpleNamespace(beta=SimpleNamespace(messages=recorder)))
    decision = harness.decide('system', 'step text', [picture()], base.tool_specs())
    assert (decision.tool, decision.arguments['turn'], decision.text) == ('drive', 0.4, 'Turning to look.')
    sent = recorder.calls[0]
    assert sent['model'] == 'claude-opus-5-5' and sent['system'] == 'system'
    assert sent['output_config'] == {'effort': 'low'} and sent['fallbacks'] == 'default'
    assert sent['betas'] == ['server-side-fallback-2026-07-01'] and 'tool_choice' not in sent and 'thinking' not in sent
    content = sent['messages'][0]['content']
    assert content[1]['type'] == 'image' and base64.b64decode(content[1]['source']['data']) == b'\xff\xd8jpeg'
    assert content[-1] == {'type': 'text', 'text': 'step text'}  # pictures first, then the text
    assert all(tool['strict'] for tool in sent['tools'])


def test_anthropic_refusal_stops_and_no_tool_call_is_re_asked():
    needs_sdk('anthropic')
    refused = SimpleNamespace(stop_reason='refusal', model='claude-opus-5-5', usage=None, content=[],
                              stop_details=SimpleNamespace(category='general_harms'))
    harness = AnthropicHarness(find('claude-opus-5-5'), client=SimpleNamespace(beta=SimpleNamespace(messages=Recorder(refused))))
    with pytest.raises(HarnessError, match='declined'):
        harness.decide('s', 't', [picture()], base.tool_specs())
    talk = SimpleNamespace(stop_reason='end_turn', model='claude-opus-5-5', usage=None,
                           content=[SimpleNamespace(type='text', text='I would drive forward.')])
    harness = AnthropicHarness(find('claude-opus-5-5'), client=SimpleNamespace(beta=SimpleNamespace(messages=Recorder(talk))))
    assert harness.decide('s', 't', [picture()], base.tool_specs()).tool is None


def test_openai_request_and_reply():
    needs_sdk('openai')
    call = SimpleNamespace(type='function_call', name='look', arguments='{"camera":"rear","wait_seconds":1,"note":"n"}', call_id='c1')
    response = SimpleNamespace(output=[SimpleNamespace(type='reasoning'), call], output_text='', model='gpt-6.2-astra',
                               usage=SimpleNamespace(input_tokens=800, output_tokens=30), incomplete_details=None)
    recorder = Recorder(response)
    harness = OpenAIHarness(find('gpt-6.2-astra'), client=SimpleNamespace(responses=recorder))
    decision = harness.decide('system', 'step text', [picture()], base.tool_specs())
    assert (decision.tool, decision.arguments) == ('look', {'camera': 'rear', 'wait_seconds': 1, 'note': 'n'})
    sent = recorder.calls[0]
    assert sent['model'] == 'gpt-6.2-astra' and sent['instructions'] == 'system'
    assert sent['tool_choice'] == 'required' and sent['parallel_tool_calls'] is False and sent['store'] is False
    assert sent['reasoning'] == {'effort': 'low'}
    parts = sent['input'][0]['content']
    assert parts[0] == {'type': 'input_text', 'text': 'step text'}
    assert parts[-1]['type'] == 'input_image' and parts[-1]['image_url'].startswith('data:image/jpeg;base64,')


def gemini_reply(payload):
    needs_sdk('google.genai')
    from google.genai import types
    recorder = Recorder(types.GenerateContentResponse.model_validate(payload))
    return recorder, GeminiHarness(find('gemini-4-hydrogen'), client=SimpleNamespace(models=SimpleNamespace(generate_content=recorder.create)))


def test_gemini_request_and_reply():
    recorder, harness = gemini_reply({
        'candidates': [{'content': {'role': 'model', 'parts': [
            {'text': 'Looking at the path.', 'thought': True},
            {'function_call': {'name': 'drive', 'args': {'forward': 0.2, 'turn': 0.0, 'seconds': 1.0, 'note': 'Clear.'}}}]},
            'finish_reason': 'STOP'}],
        'usage_metadata': {'prompt_token_count': 900, 'candidates_token_count': 30, 'thoughts_token_count': 50},
        'model_version': 'gemini-4-hydrogen'})
    decision = harness.decide('system', 'step text', [picture()], base.tool_specs())
    assert (decision.tool, decision.arguments['forward'], decision.text) == ('drive', 0.2, '')  # thoughts are not text
    assert decision.usage == {'input_tokens': 900, 'output_tokens': 80}
    sent = recorder.calls[0]
    assert sent['model'] == 'gemini-4-hydrogen'
    config = sent['config']
    assert config.system_instruction == 'system' and config.tool_config.function_calling_config.mode.value == 'ANY'
    assert config.thinking_config.thinking_level.value == 'LOW' and config.automatic_function_calling.disable
    declarations = config.tools[0].function_declarations
    assert [d.name for d in declarations] == ['drive', 'look', 'done', 'give_up']
    assert declarations[0].parameters_json_schema == base.tool_specs()[0]['parameters']
    parts = sent['contents'][0].parts
    assert parts[0].text == 'step text' and parts[-1].inline_data.mime_type == 'image/jpeg'
    assert parts[-1].inline_data.data == b'\xff\xd8jpeg'


def test_gemini_blocks_stop_the_run_and_text_is_re_asked():
    _, harness = gemini_reply({'prompt_feedback': {'block_reason': 'SAFETY'}})
    with pytest.raises(HarnessError, match='declined'):
        harness.decide('s', 't', [picture()], base.tool_specs())
    _, harness = gemini_reply({'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'I would drive.'}]},
                                               'finish_reason': 'STOP'}]})
    decision = harness.decide('s', 't', [picture()], base.tool_specs())
    assert decision.tool is None and decision.text == 'I would drive.'


# --- the operator page ---------------------------------------------------------------

def test_the_open_page_shows_both_ai_drivers(page, monkeypatch):
    operator, call = page
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-test')
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    html = call('/open')[1].decode()
    # the five comparison steps, in order, then the model run; the Router-picked A/B evaluation is folded at the bottom
    order = [html.index(f'id="{name}"') for name in ('step1', 'bot', 'step2', 'modelsA', 'modelsB', 'step3', 'instruction',
                                                     'step4', 'abStartA', 'abStartB', 'step5', 'abSubmit', 'aiCard',
                                                     'routerUrl', 'policyUrl', 'start')]
    assert order == sorted(order)
    assert 'id="addInstruction"' not in html  # both policies get one instruction
    assert '<details class="router-eval">' in html and 'Router evaluation (A/B)' in html
    fine = call('/fine-tuning')[1].decode()
    assert 'id="models"' not in fine and 'id="aiCard"' not in fine and '1 · Router, model and rover' in fine
    drivers = {d['id']: d for d in state(call)['harness']['drivers']}
    assert drivers['claude-opus-5-5']['key_set'] and not drivers['gpt-6.2-astra']['key_set']
    assert drivers['gpt-6.2-astra']['provider'] == 'openai'
    status, body = call('/api/harness/start', {'model': 'gpt-6.2-astra', 'instruction': 'Drive to the tree.'})
    assert status == 409 and 'OPENAI_API_KEY is empty' in json.loads(body)['error']


def test_an_ai_drive_moves_the_simulated_rover_and_stop_ends_it(page, monkeypatch):
    operator, call = page
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-test')
    status, body = call('/api/harness/start', {'model': 'claude-opus-5-5', 'instruction': 'Drive to the tree.'})
    assert status == 409 and 'Not connected' in json.loads(body)['error']
    connect(call)
    script = Scripted([drive(seconds=2.0)] * 50)
    monkeypatch.setenv('SCRIPTED_KEY', 'x')
    monkeypatch.setattr(rover_ui, 'MODELS', MODELS + (SCRIPTED,))
    monkeypatch.setattr(rover_ui, 'make_harness', lambda spec: script)
    status, body = call('/api/harness/start', {'model': 'scripted-1', 'instruction': 'Drive to the tree.'})
    assert status == 200, body
    assert wait_until(lambda: (state(call)['harness']['run'] or {}).get('status') == 'driving', 5)
    link = operator.link
    # Start opened a prompt ride (start_ride with the RoboColosseum fields, no mission) before the model drove
    ride = state(call)['harness']['ride']
    assert ride['phase'] == 'driving' and ride['mission'] is None and link.riding and ride['ride_id'] == link.ride_id
    assert link.robocolosseum == {'model': 'scripted-1', 'prompt': 'Drive to the tree.', 'run_id': ride['run_id']}
    assert ride['run_id'].startswith('rc-')
    status, body = call('/api/disconnect', {})
    assert status == 409 and 'Stop the AI drive first' in json.loads(body)['error']
    assert wait_until(lambda: any(sent[0] > 0 for sent in link.sent), 3)
    # the d-pad and a trial are refused while the model drives
    status, body = call('/api/drive', {'linear': 0.5, 'angular': 0})
    assert status == 409 and 'AI driver' in json.loads(body)['error']
    assert json.loads(call('/api/halt', {})[1])['ok']
    assert wait_until(lambda: not state(call)['harness']['active'], 5)
    run_state = state(call)['harness']['run']
    assert run_state['outcome'] == 'stopped' and 'STOP' in run_state['note']
    assert link.sent[-1][:2] == (0.0, 0.0)
    # the ride was ended (end_ride) and the link is back on the preview
    ride = state(call)['harness']['ride']
    assert ride['phase'] == 'ended' and not ride['error'] and not link.riding
    assert any('(prompt ride)' in line and ride['run_id'] in line for line in state(call)['events'])
    events = state(call)['events']
    ended = next(i for i, line in enumerate(events) if 'ended (end_ride, recording off)' in line)
    assert any('Camera preview back' in line for line in events[ended:])
    # Stop while the ride is closing does nothing and logs nothing
    operator.ride['phase'] = 'reconnecting'
    operator.ride_thread = threading.Thread(target=time.sleep, args=(0.5,))
    operator.ride_thread.start()
    before = len(state(call)['events'])
    assert json.loads(call('/api/harness/stop', {})[1])['ok'] and len(state(call)['events']) == before
    operator.ride_thread.join()
    record = json.loads(Path(ride['record']).read_text())
    assert record['run_id'] == ride['run_id'] and record['model'] == 'scripted-1' and record['prompt'] == 'Drive to the tree.'
    assert record['outcome'] == 'stopped' and record['log']
    assert call('/harness/picture.jpg')[0] == 200
    assert run_state['id'] == 'scripted-1'


def test_the_page_lists_every_model_in_the_registry(page, monkeypatch):
    operator, call = page
    extra = tuple(ModelSpec(f'model-{n}', f'Model {n}', 'openai', f'gpt-x-{n}', 'OPENAI_API_KEY') for n in range(5))
    monkeypatch.setattr(rover_ui, 'MODELS', MODELS + extra)
    ids = [d['id'] for d in state(call)['harness']['drivers']]
    assert ids == [spec.id for spec in MODELS] + [f'model-{n}' for n in range(5)]


def test_a_backend_that_needs_a_mission_gets_one_and_failures_are_reported(page, monkeypatch):
    operator, call = page
    connect(call)
    operator.link.requires_mission = True  # today's FrodoBots API: "Mission not found" without a mission
    monkeypatch.setenv('SCRIPTED_KEY', 'x')
    monkeypatch.setattr(rover_ui, 'MODELS', MODELS + (SCRIPTED,))
    monkeypatch.setattr(rover_ui, 'make_harness', lambda spec: Scripted([finish()]))
    operator.config = replace(operator.config, adapter_config={**operator.config.adapter_config, 'mission_slug': 'plaza-loop'})
    assert call('/api/harness/start', {'model': 'scripted-1', 'instruction': 'Drive to the tree.'})[0] == 200
    assert wait_until(lambda: not state(call)['harness']['active'], 5)
    ride = state(call)['harness']['ride']
    assert ride['mission'] == 'plaza-loop' and ride['phase'] == 'ended' and ride['detail'] == 'Next to the tree.'
    assert operator.link.robocolosseum['prompt'] == 'Drive to the tree.'  # the fields still go with the mission

    def no_mission():
        raise RuntimeError('frodobot-x has no SDK-enabled mission to ride on')
    monkeypatch.setattr(operator, '_ride_mission', no_mission)
    assert call('/api/harness/start', {'model': 'scripted-1', 'instruction': 'Drive to the tree.'})[0] == 200
    assert wait_until(lambda: not state(call)['harness']['active'], 5)
    ride = state(call)['harness']['ride']
    assert ride['phase'] == 'error' and 'no SDK-enabled mission' in ride['error']
    assert state(call)['manual']  # the preview link is still usable


def test_bot_slugs_are_lower_case_with_dashes(page):
    assert rover_ui.bot_slug(' My-Rover-One ') == 'my-rover-one'
    assert rover_ui.bot_slug('Test Rover_Two') == 'test-rover-two'
    assert rover_ui.bot_slug('--Demo.Bot  Three--') == 'demo-bot-three'
    operator, call = page
    connect(call, bot='Test-Rover-Two')
    assert state(call)['bot'] == 'test-rover-two'


class BadKey(Scripted):
    def check(self):
        raise HarnessError('OpenAI rejected OPENAI_API_KEY: Your API key has expired.')


def test_a_key_that_fails_its_check_opens_no_ride(page, monkeypatch):
    operator, call = page
    connect(call)
    monkeypatch.setenv('SCRIPTED_KEY', 'x')
    monkeypatch.setattr(rover_ui, 'MODELS', MODELS + (SCRIPTED,))
    monkeypatch.setattr(rover_ui, 'make_harness', lambda spec: BadKey([finish()]))
    assert call('/api/harness/start', {'model': 'scripted-1', 'instruction': 'Drive to the tree.'})[0] == 200
    assert wait_until(lambda: not state(call)['harness']['active'], 5)
    ride = state(call)['harness']['ride']
    assert ride['phase'] == 'error' and 'expired' in ride['error'] and 'No ride was opened' in ride['error']
    assert operator.link.rides == 0 and not operator.link.riding  # start_ride was never called
    drivers = {d['id']: d for d in state(call)['harness']['drivers']}
    assert drivers['scripted-1']['check'] == {'ok': False, 'error': 'OpenAI rejected OPENAI_API_KEY: Your API key has expired.'}


def test_the_page_checks_each_key_in_the_background(page, monkeypatch):
    operator, call = page
    good = ModelSpec('good-1', 'Good', 'scripted', 'good-1', 'SCRIPTED_KEY')
    monkeypatch.setenv('SCRIPTED_KEY', 'x')
    monkeypatch.setattr(rover_ui, 'MODELS', (good, SCRIPTED))
    monkeypatch.setattr(rover_ui, 'make_harness', lambda spec: Scripted([], spec=spec) if spec.id == 'good-1' else BadKey([]))
    operator.verify_keys = True
    assert wait_until(lambda: all(d['check'] for d in state(call)['harness']['drivers']), 5)
    checks = {d['id']: d['check'] for d in state(call)['harness']['drivers']}
    assert checks['good-1'] == {'ok': True, 'error': ''} and not checks['scripted-1']['ok']


def test_each_adapter_checks_its_key_with_a_free_model_lookup():
    needs_sdk('anthropic', 'openai', 'google.genai')
    seen = []
    anthropic_client = SimpleNamespace(models=SimpleNamespace(retrieve=lambda model: seen.append(('anthropic', model))))
    openai_client = SimpleNamespace(models=SimpleNamespace(retrieve=lambda model: seen.append(('openai', model))))
    google_client = SimpleNamespace(models=SimpleNamespace(get=lambda model: seen.append(('google', model))))
    AnthropicHarness(find('claude-opus-5-5'), client=anthropic_client).check()
    OpenAIHarness(find('gpt-6.2-astra'), client=openai_client).check()
    GeminiHarness(find('gemini-4-hydrogen'), client=google_client).check()
    assert seen == [('anthropic', 'claude-opus-5-5'), ('openai', 'gpt-6.2-astra'), ('google', 'gemini-4-hydrogen')]


def test_only_this_computers_page_can_drive_the_rover(page):
    import http.client
    operator, call = page
    base = next(c.cell_contents for c in call.__closure__ if isinstance(c.cell_contents, str) and c.cell_contents.startswith('http'))
    port = int(base.rsplit(':', 1)[1])

    def raw(method, path, headers, body=None):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read() or b'{}')

    json_body = json.dumps({'linear': 0.5, 'angular': 0})
    own = f'http://127.0.0.1:{port}'
    # another web site open in the browser: a simple cross-site POST (text/plain) or a JSON one with its Origin
    assert raw('POST', '/api/drive', {'Origin': 'https://evil.example', 'Content-Type': 'text/plain'}, json_body)[0] == 403
    assert raw('POST', '/api/drive', {'Origin': 'https://evil.example', 'Content-Type': 'application/json'}, json_body)[0] == 403
    assert raw('POST', '/api/drive', {'Origin': f'http://127.0.0.1:{port + 1}', 'Content-Type': 'application/json'}, json_body)[0] == 403
    assert raw('POST', '/api/drive', {'Origin': 'null', 'Content-Type': 'application/json'}, json_body)[0] == 403
    assert raw('POST', '/api/harness/start', {'Content-Type': 'text/plain'}, json_body)[0] == 415
    # DNS rebinding: the attacker's host name pointed at 127.0.0.1
    assert raw('GET', '/api/state', {'Host': f'evil.example:{port}'})[0] == 403
    assert raw('POST', '/api/halt', {'Host': f'evil.example:{port}', 'Content-Type': 'application/json'}, '{}')[0] == 403
    # the page itself, by IP or by name
    assert raw('GET', '/api/state', {'Host': f'localhost:{port}'})[0] == 200
    status, body = raw('POST', '/api/connect', {'Origin': own, 'Content-Type': 'application/json'}, json.dumps({'bot': 'frodobot-x'}))
    assert status == 200 and body['ok']


# --- several instructions: stages done in order, success only when every one is done -------------

def test_two_instructions_succeed_only_after_both_are_done():
    harness = Scripted([drive(), finish(note='At the tree.'), drive(), finish(note='Back at the start.')])
    rover = FakeRover()
    job = run(harness, rover, instruction=['Drive to the nearest tree.', 'Return to your starting position.'])
    assert job.outcome == 'done' and job.success
    assert [(s['status'], s['step']) for s in job.stages] == [('done', 2), ('done', 4)]
    first, after_stage_1 = harness.requests[0]['text'], harness.requests[2]['text']
    assert 'in 2 stages to do in order' in first and '1. Drive to the nearest tree. <- CURRENT STAGE' in first
    assert '2. Return to your starting position. (later)' in first
    assert '1. Drive to the nearest tree. DONE at step 2: "At the tree."' in after_stage_1
    assert '2. Return to your starting position. <- CURRENT STAGE' in after_stage_1
    assert 'this is the last stage' in after_stage_1
    # after the first stage the model also gets where it started: GPS distance and the starting picture
    assert 'Starting position (GPS, approximate' in after_stage_1 and 'm from it' in after_stage_1
    labels = [p.label for p in harness.requests[2]['pictures']]
    assert labels[0] == 'front camera' and labels[-1].startswith('starting position')
    assert job.snapshot()['success'] and any(e['kind'] == 'stage' for e in job.log)


def test_giving_up_or_a_limit_in_a_later_stage_is_not_a_success():
    job = run(Scripted([finish(note='At the tree.'), finish('give_up', 'Stuck on the slope.')]), FakeRover(),
              instruction=['Drive to the tree.', 'Come back.'])
    assert job.outcome == 'give_up' and not job.success
    assert [s['status'] for s in job.stages] == ['done', 'failed']
    assert '1 of 2 stages done' in job.log[-1]['text']

    job = run(Scripted([drive(), drive()]), FakeRover(), instruction=['Drive to the tree.', 'Come back.'], max_steps=2)
    assert job.outcome == 'limit' and not job.success
    assert [s['status'] for s in job.stages] == ['failed', 'pending']


def test_too_many_or_no_instructions_are_refused():
    with pytest.raises(ValueError):
        HarnessRun(Scripted([]), FakeRover(), [' ', ''])
    with pytest.raises(ValueError):
        HarnessRun(Scripted([]), FakeRover(), [f'Step {n}.' for n in range(11)])


class StuckRover(FakeRover):
    def command(self, forward, turn):
        self.commands.append((forward, turn, time.monotonic()))  # the wheels spin; the GPS does not move


def test_the_model_is_told_when_its_moves_go_nowhere():
    harness = Scripted([drive(), drive(), drive(), finish()])
    run(harness, StuckRover())
    assert 'camera view barely changed in your last 3 moves' in harness.requests[3]['text']
    assert 'probably stuck or slipping' in harness.requests[3]['text']
    assert 'stuck or slipping' not in harness.requests[2]['text']
    assert 'the camera view barely changed (the rover probably did not move)' in harness.requests[1]['text']


def test_the_page_runs_several_instructions_with_its_own_limits(page, monkeypatch):
    operator, call = page
    html = call('/open')[1].decode()
    for name in ('instructionList', 'maxSteps', 'maxMinutes', 'aiStages'):
        assert f'id="{name}"' in html
    connect(call)
    script = Scripted([finish(note='At the tree.'), finish(note='Back.')])
    monkeypatch.setenv('SCRIPTED_KEY', 'x')
    monkeypatch.setattr(rover_ui, 'MODELS', MODELS + (SCRIPTED,))
    monkeypatch.setattr(rover_ui, 'make_harness', lambda spec: script)
    for bad, error in (({'instructions': [f'S{n}' for n in range(11)]}, 'At most 10'),
                       ({'instructions': ['Go.'], 'max_steps': 3}, 'Max steps'),
                       ({'instructions': ['Go.'], 'max_minutes': 0}, 'Max minutes')):
        status, body = call('/api/harness/start', {'model': 'scripted-1', **bad})
        assert status == 409 and error in json.loads(body)['error']
    status, body = call('/api/harness/start', {'model': 'scripted-1', 'instructions': ['Drive to the tree.', ' ', 'Come back.'],
                                               'max_steps': 20, 'max_minutes': 15})
    assert status == 200, body
    assert wait_until(lambda: not state(call)['harness']['active'], 5)
    h = state(call)['harness']
    assert h['ride']['instructions'] == ['Drive to the tree.', 'Come back.']
    assert h['run']['success'] and h['run']['max_steps'] == 20 and h['run']['max_run_s'] == 900
    record = json.loads(Path(h['ride']['record']).read_text())
    assert record['success'] and [s['status'] for s in record['stages']] == ['done', 'done']
    assert record['prompt'] == '1. Drive to the tree.\n2. Come back.'


def test_every_model_is_told_gps_is_only_a_hint():
    for spec in MODELS:
        prompt = make_harness(spec).system_prompt()
        assert 'GPS and compass are approximate' in prompt and 'Never decide from GPS alone' in prompt
        assert 'The pictures are your main source' in prompt
        assert 'Turning in place (forward 0 with a turn) makes the rover drift backward' in prompt
        assert 'Prefer turning while driving forward' in prompt


def test_the_model_gets_every_earlier_move_and_totals_since_the_start():
    moves = [drive(forward=0.3, turn=0.0, seconds=0.2, note=f'Move {n}.') for n in range(14)]
    moves[3] = drive(forward=0.0, turn=0.6, seconds=0.2, note='Rotate.')
    moves[5] = drive(forward=-0.2, turn=0.0, seconds=0.2, note='Back up.')
    harness = Scripted(moves + [finish()])
    run(harness, FakeRover())
    text = harness.requests[14]['text']  # step 15: 14 moves behind it
    assert 'Your earlier moves since the start (2, oldest first, one line each):' in text
    assert '1. drive forward +0.30, turn +0.00, 0.2 s' in text and '2. drive forward +0.30, turn +0.00, 0.2 s' in text
    assert 'Your most recent steps (oldest first), with your notes and what each move did:' in text
    assert '4. drive forward +0.00, turn +0.60 for 0.2 s. You noted: "Rotate."' in text
    assert 'Totals since the start: 14 drives; 2.4 s forward, 0.2 s in reverse, 1 rotations in place' in text
    assert 'the compass now differs from the start by' in text and '(approximate)' in text
    assert 'GPS moved about' in text and '(GPS and compass approximate)' in text
    assert 'the camera view changed a lot' in text  # forward moves change the (simulated) view
    rotate = next(line for line in text.splitlines() if line.startswith('4. drive'))
    assert rotate.endswith('Turning in place: the rover may have drifted backward.')
    assert 'drifted backward' not in next(line for line in text.splitlines() if line.startswith('5. drive'))


class LaggyRover(FakeRover):
    """The video arrives late: for 0.8 s after a stop the frames still show the rover moving."""

    def __init__(self):
        super().__init__()
        self.moving_until = 0.0

    def halt(self):
        self.moving_until = time.monotonic() + 0.8
        return super().halt()

    def frame(self, camera):
        now = time.monotonic()
        shade = int(now * 50) % 200 if now < self.moving_until else 100
        return np.full((288, 512, 3), shade, dtype=np.uint8), now


def test_after_a_move_the_picture_waits_for_the_view_to_go_still():
    harness = Scripted([drive(seconds=0.2), finish()])
    job = run(harness, LaggyRover())
    assert job.outcome == 'done' and job.still_after_s >= 0.8
    assert job.still_after_s < base.STILL_MAX_S
