"""run_nscc_eval.sh verifies the installation, and reports every problem, before it starts anything."""
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / 'scripts/run_nscc_eval.sh'
DRIVERS = {'yam': ['pyrealsense2', 'i2rt.robots.get_robot'],
           'so101': ['lerobot.robots.so_follower', 'scservo_sdk', 'pyrealsense2'],
           'bi_so101': ['lerobot.robots.so_follower', 'scservo_sdk', 'pyrealsense2']}
RUNTIME = '''
import yaml
class RuntimeConfig:
    @staticmethod
    def from_yaml(path):
        if not yaml.safe_load(open(path)).get('models'):
            raise ValueError('models must be nonempty')
'''

KEY_SERVER = 'key_server:\n  url: http://keys.example:9180\n  device_id: {}   # comment\n'


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def problems(report):
    """The numbered problems, without relay ports that something else uses on the machine running the tests."""
    return [line for line in re.findall(r'^\d+\. (.*)', report, re.M) if not line.startswith('Relay ports in use')]


class Station:
    """A complete installation with stand-ins for the drivers and the Policy Server; tests then break parts of it."""

    def __init__(self, root, embodiment='yam'):
        self.embodiment = embodiment
        self.client, self.policy, self.stubs = root / 'client dir', root / 'policy', root / 'stubs'
        self.started = root / 'started'
        self.server_config = self.policy / f"configs/local-runtime-{embodiment.replace('_', '-')}.yaml"
        self.robot_config = self.client / f'configs/robot.{embodiment}.yaml'
        port = free_port()
        for folder in (self.client / 'configs', self.client / 'scripts', self.policy / 'configs', self.policy / 'scripts'):
            folder.mkdir(parents=True)
        shutil.copy(REPO / 'scripts/eval_gui.py', self.client / 'scripts')
        self.robot_config.write_text(
            f'url: wss://router.example/ws\ntoken: SECRET\nrobot_type: {embodiment}\n'
            f'policy_server_url: ws://127.0.0.1:{port}\ncameras: {{head_image: "1"}}\n')
        self.server_config.write_text(f'port: {port}\nmodels: [{{name: m}}]\n')
        for config in (self.robot_config, self.server_config):
            shutil.copy(config, f'{config}.example')
        start = f'touch "{self.started}"\n'
        (self.policy / 'scripts/policy_server_relay.py').write_text(f'open({str(self.started)!r}, "w")\n')
        executable(self.policy / '.venv/bin/colosseum-policy-local', f'#!/bin/sh\n{start}exit 1\n')
        for checkout in (self.client, self.policy):
            executable(checkout / '.venv/bin/python',
                       f'#!/bin/sh\nPYTHONPATH="{self.stubs}:{REPO / "src"}" exec "{sys.executable}" "$@"\n')
        for module in ['fastapi', 'uvicorn', 'anthropic', *DRIVERS[embodiment]]:
            self.module(module)
        self.module('colosseum_policy_server.local_runtime', RUNTIME)
        executable(root / 'bin/tailscale', f'#!/bin/sh\necho "100.64.0.1 colosseum-{embodiment} user linux active"\n')
        self.path = f"{root / 'bin'}:{os.environ['PATH']}"

    def module(self, name, text=''):
        *packages, leaf = name.split('.')
        folder = self.stubs
        for package in packages:
            folder /= package
            folder.mkdir(parents=True, exist_ok=True)
            (folder / '__init__.py').touch()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'{leaf}.py').write_text(text)

    def uninstall(self, name):
        """Fails to import even if the test environment has the real package."""
        self.module(name, f'raise ModuleNotFoundError("No module named {name.split(".")[0]!r}")\n')

    def run(self, *args):
        env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'TS_HOST')}
        return subprocess.run(
            ['bash', str(LAUNCHER), '-e', self.embodiment, '--client-dir', str(self.client),
             '--policy-dir', str(self.policy), *args],
            capture_output=True, text=True, timeout=60, env={**env, 'PATH': self.path})

    def blocked(self, *args):
        """The launcher's report, after making sure that a real start was refused and started nothing."""
        result = self.run(*args)
        assert result.returncode == 1, result.stdout + result.stderr
        assert not self.started.exists() and not (self.client / 'local').exists()
        assert 'SECRET' not in result.stdout + result.stderr
        return result.stderr


@pytest.mark.parametrize('embodiment', DRIVERS)
def test_a_complete_install_passes_without_starting_anything(tmp_path, embodiment):
    if embodiment != 'yam' and sys.version_info < (3, 12):
        pytest.skip('LeRobot needs Python 3.12')
    station = Station(tmp_path, embodiment)
    result = station.run('--check')
    assert result.returncode == 0, result.stderr
    assert 'Install check passed' in result.stdout and not result.stderr
    assert not station.started.exists() and not (station.client / 'local').exists()


@pytest.mark.skipif(sys.version_info < (3, 12), reason='LeRobot needs Python 3.12')
def test_an_evaluation_starts_after_the_check_passes(tmp_path):
    station = Station(tmp_path, 'bi_so101')   # no relays, so the Policy Server is the first thing started
    result = station.run()
    assert 'Install check passed' in result.stdout and station.started.exists()
    assert 'the Policy Server exited' in result.stderr


def test_a_missing_client_venv_gets_both_install_commands(tmp_path):
    station = Station(tmp_path)
    shutil.rmtree(station.client / '.venv')
    report = station.blocked()
    assert len(problems(report)) == 1 and 'The Client is not installed' in report
    assert 'uv sync --inexact --extra yam --extra gui' in report
    assert "'i2rt @ git+https://github.com/i2rt-robotics/i2rt.git@" in report
    assert 'client\\ dir &&' in report   # the path is quoted for the shell


def test_a_missing_i2rt_gets_the_command_from_the_docs(tmp_path):
    station = Station(tmp_path)
    station.uninstall('i2rt.robots.get_robot')
    report = station.blocked()
    assert len(problems(report)) == 1 and "No module named 'i2rt'" in report
    assert 'uv sync --' not in report
    documented = re.search(r'uv pip install [^\n]*\\\n\s*\'i2rt @ [^\']+\'', (REPO / 'docs/yam.md').read_text())
    assert re.sub(r'\\\n\s*', '', documented[0]) in report
    pin = re.search(r'i2rt\.git@\w+', documented[0])[0]
    assert pin in (REPO / 'scripts/finish_yam_setup.sh').read_text()


def test_missing_packages_are_listed_with_a_command_that_keeps_i2rt(tmp_path):
    station = Station(tmp_path)
    station.uninstall('anthropic')
    station.uninstall('pyrealsense2')
    report = station.blocked()
    assert len(problems(report)) == 1 and '- anthropic: ' in report and '- pyrealsense2: ' in report
    assert "uv pip install --python .venv/bin/python -e '.[yam,gui]'" in report and 'uv sync' not in report


@pytest.mark.skipif(sys.version_info < (3, 12), reason='LeRobot needs Python 3.12')
def test_so101_eef_control_needs_placo(tmp_path):
    station = Station(tmp_path, 'so101')
    station.uninstall('placo')
    assert station.run('--check').returncode == 0
    with station.robot_config.open('a') as config:
        config.write('llm_control_mode: eef_delta_pose\n')
    report = station.blocked()
    assert '- placo: ' in report and "'.[so101-eef,gui]'" in report


def test_a_client_venv_too_old_for_lerobot_is_reported(tmp_path):
    station = Station(tmp_path, 'so101')
    executable(station.client / '.venv/bin/python', '#!/bin/sh\nexit 1\n')
    report = station.blocked()
    assert 'older than Python 3.12' in report and 'uv sync --python 3.12 --inexact --extra so101 --extra gui' in report


def test_a_missing_policy_server_config_suggests_its_example(tmp_path):
    station = Station(tmp_path)
    station.server_config.unlink()
    (station.policy / 'configs/local-runtime-yam-local.yaml.example').touch()
    report = station.blocked()
    assert len(problems(report)) == 1
    assert 'cp configs/local-runtime-yam.yaml.example configs/local-runtime-yam.yaml' in report
    assert 'yam-local' not in report and not station.server_config.exists()


def test_a_missing_config_without_an_example_does_not_suggest_a_copy(tmp_path):
    report = Station(tmp_path).blocked('--server-config', 'configs/other.yaml')
    assert 'configs/other.yaml, and it has no .example' in report and ' cp ' not in report


def test_several_problems_are_reported_together(tmp_path):
    station = Station(tmp_path)
    shutil.rmtree(station.client / '.venv')
    shutil.rmtree(station.policy / '.venv')
    (station.policy / 'scripts/policy_server_relay.py').unlink()
    station.server_config.unlink()
    station.robot_config.unlink()
    for args in ((), ('--check',)):
        report = station.blocked(*args)
        assert len(problems(report)) == 5
        for text in ('policy_server_relay.py', 'The Policy Server is not installed', 'Missing Policy Server config',
                     'The Client is not installed', 'Missing robot config', 'Not validated yet'):
            assert text in report


def test_a_missing_policy_server_checkout_does_not_hide_client_problems(tmp_path):
    station = Station(tmp_path)
    shutil.rmtree(station.policy)
    shutil.rmtree(station.client / '.venv')
    report = station.blocked()
    assert 'git clone ' in report and 'The Client is not installed' in report


def test_rejected_configs_are_reported_together_without_their_contents(tmp_path):
    station = Station(tmp_path)
    station.server_config.write_text(station.server_config.read_text().replace('[{name: m}]', '[]'))
    station.robot_config.write_text(station.robot_config.read_text() + 'unknown_key: 1\n')
    report = station.blocked()
    assert 'models must be nonempty' in report and 'unsupported keys: unknown_key' in report
    assert 'Traceback' not in report
    station.robot_config.write_text(station.robot_config.read_text() + 'token: "SECRET\n')
    assert 'The Client rejects its robot config' in station.blocked()


def test_a_wrong_policy_server_url_is_reported(tmp_path):
    station = Station(tmp_path)
    station.server_config.write_text('port: 1\nmodels: [{name: m}]\n')
    assert 'set policy_server_url: ws://127.0.0.1:1' in station.blocked()


def test_busy_ports_and_an_offline_job_block_a_start_but_not_the_check(tmp_path):
    station = Station(tmp_path)
    executable(tmp_path / 'bin/tailscale', '#!/bin/sh\necho "100.64.0.1 colosseum-yam user linux offline"\n')
    port = int(station.server_config.read_text().split()[1])
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(('127.0.0.1', port))
        server.listen(16)
        report = station.blocked()
        assert f'Port {port} is in use' in report and 'colosseum-yam is offline' in report
        result = station.run('--check')
    assert result.returncode == 0, result.stderr
    assert f'NOTE: Port {port} is in use' in result.stdout and 'NOTE: colosseum-yam is offline' in result.stdout


def use_key_server(station, reply, device='station-7'):
    """Give the station a key_server section, and a key_status command that prints this reply."""
    example = station.server_config.with_name(station.server_config.name + '.example')
    example.write_text(example.read_text() + KEY_SERVER.format('yam-station-i'))
    station.server_config.write_text(station.server_config.read_text() + KEY_SERVER.format(device))
    station.module('colosseum_policy_server.key_status',
                   f'import sys\nassert sys.argv[1] == "--config"\nprint({reply!r})\n')


def test_the_copy_suggestion_mentions_the_key_server_id(tmp_path):
    station = Station(tmp_path)
    use_key_server(station, '{}')
    station.server_config.unlink()
    report = station.blocked()
    assert len(problems(report)) == 1 and "set key_server.device_id in it to this station's registered ID" in report


@pytest.mark.parametrize('name', ['configs/local-runtime-yam.yaml', 'configs/mine.yaml'])
def test_a_placeholder_key_server_id_is_reported(tmp_path, name):
    station = Station(tmp_path)
    use_key_server(station, 'not asked', device='"yam-station-i"')
    if not name.endswith('yam.yaml'):
        station.server_config.rename(station.policy / name)
    result = station.run('--check', '--server-config', name)
    assert result.returncode == 1 and len(problems(result.stderr)) == 1
    assert "still the example's placeholder: yam-station-i" in result.stderr and 'WARNING' not in result.stdout


@pytest.mark.parametrize('reply, warning', [
    ('{"models": {"m": {"provider": "openai", "status": "enabled"}}, "vla_models": {}}', None),
    ('{"models": {"m": {"provider": "openai", "status": "paused"}, "n": {"provider": "xai", "status": "no_key"}}}',
     'WARNING: openai is paused on the key server: m\nWARNING: xai has no key on the key server: n\n'),
    ('{"error": "key server: unreachable: no answer", "models": {}}', 'WARNING: key server: unreachable: no answer - '),
    ('{"error": "key server: unauthorized: refused"}', 'WARNING: key server: unauthorized: refused - '),
    ('', 'WARNING: could not ask the key server')])
def test_key_server_trouble_only_warns(tmp_path, reply, warning):
    station = Station(tmp_path)
    use_key_server(station, reply)
    result = station.run('--check')
    assert result.returncode == 0 and not result.stderr, result.stderr
    assert (warning in result.stdout) if warning else ('WARNING' not in result.stdout)


def test_help_documents_the_check():
    result = subprocess.run(['bash', str(LAUNCHER), '--help'], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0 and '--check  ' in result.stdout
