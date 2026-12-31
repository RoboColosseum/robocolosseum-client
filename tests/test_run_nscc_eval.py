"""scripts/run_nscc_eval.sh replaces a setup that is already running. The programs are stand-ins, and `ps` shows
the script only those, so running this on a station does not stop its evaluation."""
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / 'scripts/run_nscc_eval.sh'
STANDIN = '''import signal, sys, time
def stop(*_):
    time.sleep({delay})
    open({log!r}, 'a').write({name!r} + '\\n')
    sys.exit(0)
signal.signal(signal.SIGTERM, {handler})
open({log!r} + '.up', 'a').write({name!r} + '\\n')
time.sleep(120)
'''


class Station:
    def __init__(self, root):
        self.root, self.log, self.procs = root, root / 'stopped', []
        self.client, self.policy, self.bin = root / 'client', root / 'policy', root / 'bin'
        for folder in (self.client / 'scripts', self.client / 'configs', self.client / '.venv/bin',
                       self.policy / 'scripts', self.policy / 'configs', self.policy / '.venv/bin', self.bin):
            folder.mkdir(parents=True)
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        (self.client / 'configs/robot.bi_so101.yaml').write_text(f'policy_server_url: ws://127.0.0.1:{port}\n')
        (self.policy / 'configs/local-runtime-bi-so101.yaml').write_text(f'port: {port}\n')
        self.program(self.client / 'scripts/eval_gui.py', 'gui')
        self.program(self.policy / 'scripts/policy_server_relay.py', 'relay')
        self.program(self.policy / '.venv/bin/colosseum-policy-local', 'server')
        # The new setup gets as far as its Policy Server, which exits: by then the old one must be gone.
        self.tool(self.client / '.venv/bin/python', 'exit 0')
        self.tool(self.policy / '.venv/bin/python', 'exit 0')
        self.tool(self.bin / 'ps', f'/bin/ps "$@" | grep -F -e "{root}"')
        self.http('200')

    def tool(self, path, body):
        path.write_text(f'#!/bin/bash\n{body}\n')
        path.chmod(0o755)

    def http(self, code):
        self.tool(self.bin / 'curl', f'echo "$@" >> {self.root}/requests; printf {code}')

    def program(self, path, name, delay=0, handler='stop'):
        path.write_text(STANDIN.format(name=name, delay=delay, handler=handler, log=str(self.log)))
        path.chmod(0o755)

    def start(self, *paths):
        for path in paths:
            self.procs.append(subprocess.Popen([sys.executable, str(path)]))
        up = Path(f'{self.log}.up')
        deadline = time.time() + 10
        while not up.exists() or len(up.read_text().split()) < len(self.procs):
            assert time.time() < deadline
            time.sleep(.05)

    def start_all(self):
        self.start(self.policy / 'scripts/policy_server_relay.py', self.policy / '.venv/bin/colosseum-policy-local',
                   self.client / 'scripts/eval_gui.py')

    def run(self, *args):
        # Reap the stand-ins as they end: a zombie still shows in ps.
        new = subprocess.Popen(['bash', str(SCRIPT), '-e', 'bi_so101', '--client-dir', str(self.client),
                                '--policy-dir', str(self.policy), *args], text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, env={**os.environ, 'PATH': f'{self.bin}:{os.environ["PATH"]}'})
        deadline = time.time() + 60
        while new.poll() is None and time.time() < deadline:
            self.alive()
            time.sleep(.05)
        if new.poll() is None:
            new.kill()
        return new.communicate()[0]

    def alive(self):
        return [p for p in self.procs if p.poll() is None]

    def stopped(self):
        return self.log.read_text().split() if self.log.exists() else []


@pytest.fixture
def station(tmp_path):
    s = Station(tmp_path)
    yield s
    for p in s.alive():
        p.send_signal(signal.SIGKILL)
        p.wait()
    subprocess.run(['pkill', '-KILL', '-f', str(tmp_path)])  # what a launcher started


def test_running_setup_is_stopped_gui_first(station):
    station.start_all()
    station.program(station.policy / '.venv/bin/colosseum-policy-local', 'new')
    station.tool(station.policy / '.venv/bin/colosseum-policy-local', 'echo new server; exit 1')
    out = station.run()
    assert 'Stopping the setup that is already running' in out and 'the Policy Server exited' in out, out
    assert not station.alive()
    assert station.stopped()[0] == 'gui' and sorted(station.stopped()) == ['gui', 'relay', 'server']


def test_leftovers_without_a_gui_are_stopped(station):
    station.start(station.policy / 'scripts/policy_server_relay.py')
    station.tool(station.policy / '.venv/bin/colosseum-policy-local', 'exit 1')
    station.run()
    assert station.stopped() == ['relay'] and not (station.root / 'requests').exists()


def test_a_recording_is_only_ended_with_force(station):
    station.start_all()
    station.http('409')
    station.tool(station.policy / '.venv/bin/colosseum-policy-local', 'exit 1')
    out = station.run()
    assert 'an evaluation is being recorded' in out and '--force' in out, out
    assert len(station.alive()) == 3 and not station.stopped()
    station.run('--force')
    assert not station.alive() and station.stopped()[0] == 'gui'


def test_a_wrong_config_leaves_the_running_setup_alone(station):
    station.start_all()
    station.tool(station.client / '.venv/bin/python', 'exit 1')
    assert 'is not valid for this Client' in station.run()
    assert len(station.alive()) == 3


def test_a_stuck_relay_is_killed(station):
    station.program(station.policy / 'scripts/policy_server_relay.py', 'relay', handler='signal.SIG_IGN')
    station.start(station.policy / 'scripts/policy_server_relay.py')
    station.tool(station.policy / '.venv/bin/colosseum-policy-local', 'exit 1')
    station.run()
    assert not station.alive() and not station.stopped()


def test_nothing_running_says_nothing(station):
    station.tool(station.policy / '.venv/bin/colosseum-policy-local', 'exit 1')
    assert 'Stopping the setup' not in station.run()


def test_a_second_launcher_replaces_the_first(station):
    port = (station.policy / 'configs/local-runtime-bi-so101.yaml').read_text().split()[1]
    server = station.policy / '.venv/bin/colosseum-policy-local'
    server.write_text(f'#!{sys.executable}\nimport socket\nlistener = socket.create_server(("127.0.0.1", {port}))\n'
                      + server.read_text())
    station.tool(station.client / '.venv/bin/python',
                 f'case "$1" in *eval_gui.py) exec {sys.executable} "$@" ;; esac')
    up = Path(f'{station.log}.up')

    def launch(expected):
        p = subprocess.Popen(['bash', str(SCRIPT), '-e', 'bi_so101', '--client-dir', str(station.client),
                              '--policy-dir', str(station.policy)], stdout=subprocess.DEVNULL,
                             env={**os.environ, 'PATH': f'{station.bin}:{os.environ["PATH"]}'})
        station.procs.append(p)
        deadline = time.time() + 30
        while not up.exists() or up.read_text().split().count('gui') < expected:
            station.alive()
            assert time.time() < deadline
            time.sleep(.05)
        return p

    first = launch(1)
    second = launch(2)
    assert first.poll() is not None and second.poll() is None
    assert station.stopped() == ['gui', 'server']
    subprocess.run(['pkill', '-TERM', '-f', f'scripts/eval_gui.py .*{station.policy}'])
    second.wait(30)
    assert station.stopped() == ['gui', 'server'] * 2
