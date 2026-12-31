"""scripts/setup_station.sh installs what a new station laptop lacks. Every command that would install or change
something is a stand-in that logs its arguments, so this runs anywhere and touches nothing."""
import os
import pty
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SETUP = REPO / 'scripts/setup_station.sh'
POLICY_MODULES = ['colosseum_policy_server', 'inspect_robots_agent', 'dream']
CLIENT_MODULES = {'yam': ['pyrealsense2', 'i2rt'], 'so101': ['lerobot', 'scservo_sdk'], 'bi_so101': ['lerobot', 'scservo_sdk']}
# Stands in for uv: creates the .venv folders with the packages that each command would install.
UV = r'''
venv() {{ mkdir -p "$1/.venv/bin" "$1/.venv/site"
  printf '#!/bin/sh\nPYTHONPATH="%s" exec "{python}" -S "$@"\n' "$PWD/$1/.venv/site" > "$1/.venv/bin/python"
  chmod +x "$1/.venv/bin/python"; }}
add() {{ for m in "$@"; do touch "$site/$m.py"; done; }}
if [ -e {root}/uv-fails ]; then echo 'uv: no network' >&2; exit 1; fi
site=$PWD/.venv/site
case "$*" in
  *dreamlabs*) venv .; add {policy}; cp .venv/bin/python .venv/bin/colosseum-policy-local ;;
  sync*) venv .; add colosseum_client fastapi uvicorn anthropic pyrealsense2 lerobot scservo_sdk
         case "$*" in *so101-eef*) add placo ;; esac ;;
  *i2rt*) site=$(dirname "$4")/../site; add i2rt ;;
esac
'''


class Laptop:
    def __init__(self, root, embodiment='yam'):
        self.root, self.embodiment = root, embodiment
        self.client, self.policy = root / 'my client', root / 'policy'
        self.bin, self.home, self.sys, self.rules = (root / n for n in ('bin', 'home', 'sys', 'rules'))
        for folder in (self.client / 'configs', self.policy / 'configs', self.bin, self.home, self.rules,
                       self.sys / 'class/net', self.sys / 'bus/usb/devices', self.sys / 'drivers/gs_usb'):
            folder.mkdir(parents=True)
        self.log = root / 'log'
        self.log.touch()
        # Only these programs exist, so what the machine running the tests has does not matter.
        for name in ('bash sh awk sed grep cat dirname basename readlink mktemp rm mkdir touch chmod cp id env '
                     'install').split():
            (self.bin / name).symlink_to(shutil.which(name))
        self.uv = UV.format(python=sys.executable, root=root, policy=' '.join(POLICY_MODULES))
        self.tool('uname', 'echo Linux')
        self.tool('pgrep', 'exit 1')
        self.tool('sudo', 'exec "$@"')
        self.tool('ip')
        self.tool('udevadm', '[ "$1" != info ] || cat "$5/serial"')
        for name in ('python3', 'git'):
            self.tool(name)
        self.tool('apt-get', f'[ "$1" = update ] || for t in ffmpeg g++ make curl; do [ -e {self.bin}/$t ] || cp {self.bin}/git {self.bin}/$t; done')

    def tool(self, name, body='', folder=None):
        path = (folder or self.bin) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'#!/bin/bash\necho "{name} $*" >> "{self.log}"\n{body}\n')
        path.chmod(0o755)

    def adapter(self, name, serial):
        device = self.sys / 'class/net' / name / 'device'
        device.mkdir(parents=True)
        (device / 'driver').symlink_to(self.sys / 'drivers/gs_usb')
        (device.parent / 'serial').write_text(f'ID_SERIAL_SHORT={serial}\n')

    def installed(self):
        """Everything is there already; tests then take parts away."""
        for name in ('ffmpeg', 'curl', 'g++', 'make'):
            self.tool(name)
        self.tool('uv', self.uv)
        env = {'PATH': str(self.bin)}
        subprocess.run([self.bin / 'uv', 'sync', 'dreamlabs'], cwd=self.policy, env=env, check=True)
        subprocess.run([self.bin / 'uv', 'sync', 'so101-eef'], cwd=self.client, env=env, check=True)
        (self.client / '.venv/site/i2rt.py').touch()
        (self.root / 'Python.h').touch()
        (self.client / '.venv/site/sysconfig.py').write_text(f'def get_path(name): return {str(self.root)!r}\n')
        for name in ('99-yam-can.rules', '99-realsense-no-autosuspend.rules'):
            (self.rules / name).write_text('mine\n')
        self.log.write_text('')

    def command(self, *args):
        return ['bash', str(SETUP), '-e', self.embodiment, '--client-dir', str(self.client),
                '--policy-dir', str(self.policy), *args]

    @property
    def env(self):
        return {'PATH': str(self.bin), 'HOME': str(self.home), 'STATION_SYS_DIR': str(self.sys),
                'STATION_RULES_DIR': str(self.rules)}

    def run(self, *args):
        """Without a terminal."""
        r = subprocess.run(self.command(*args), env=self.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def answer(self, *replies, args=()):
        """On a terminal, giving one reply to each prompt."""
        master, slave = pty.openpty()
        p = subprocess.Popen(self.command(*args), env=self.env, stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        out, seen, replies, deadline = '', 0, list(replies), time.time() + 60
        while time.time() < deadline:
            if select.select([master], [], [], .1)[0]:
                try:
                    data = os.read(master, 4096)
                except OSError:  # Linux, when the script has ended
                    break
                if not data:
                    break
                out += data.decode()
            elif p.poll() is not None:
                break
            if replies and re.search(r'(\[y/N\]|to stop:) $', out[seen:]):
                seen = len(out)
                reply = replies.pop(0)
                if callable(reply):
                    reply = reply()
                os.write(master, f'{reply}\n'.encode())
        p.kill() if p.poll() is None else None
        os.close(master)
        assert not replies, out
        return p.wait(), out.replace('\r\n', '\n')

    def calls(self, name=''):
        return [line for line in self.log.read_text().splitlines() if line.startswith(name)]


@pytest.fixture
def laptop(tmp_path):
    return Laptop(tmp_path)


def test_first_run_installs_everything_and_the_next_does_nothing(laptop):
    laptop.adapter('can0', 'RIGHT1')
    laptop.adapter('can1', 'LEFT1')
    # The official installer, reduced to what it does here: put uv in ~/.local/bin, which is not on PATH.
    laptop.tool('uv', laptop.uv, laptop.root / 'download')
    installer = f'mkdir -p "$UV_INSTALL_DIR"; cp {laptop.root}/download/uv "$UV_INSTALL_DIR/uv"'
    laptop.tool('curl', f"printf '%s\\n' '{installer}' > \"$4\"")
    code, out = laptop.answer('y', '2')
    assert code == 0 and 'Station setup done' in out, out
    assert 'apt-get install -y ffmpeg build-essential' in laptop.calls('apt-get')[1]
    assert [c for c in laptop.calls('uv')] == [
        'uv sync --locked --inexact --extra agent --extra dreamlabs',
        'uv sync --locked --inexact --extra yam --extra gui --python 3.12 --managed-python',
        next(c for c in laptop.calls('uv') if 'i2rt @ git+' in c)]
    rule = (laptop.rules / '99-yam-can.rules').read_text()
    assert 'ID_SERIAL_SHORT}=="LEFT1", NAME="can_left"' in rule and 'ID_SERIAL_SHORT}!="LEFT1", NAME="can_right"' in rule
    assert '/usr/sbin/ip link set $name type can bitrate 1000000' in rule
    ip = laptop.calls('ip')
    assert 'ip link set setup_can1 name can_left' in ip and 'ip link set setup_can0 name can_right' in ip
    assert ip[-1] == 'ip link set can_left up'

    laptop.log.write_text('')
    code, out = laptop.run()
    assert code == 0 and not laptop.calls('uv') and not laptop.calls('sudo'), out


def test_without_a_terminal_it_prints_the_commands_and_changes_nothing(laptop):
    code, out = laptop.run()
    assert code == 1 and not laptop.calls('sudo') and not laptop.calls('uv') and not list(laptop.rules.iterdir())
    for text in ('apt-get install -y ffmpeg curl build-essential', '99-yam-can.rules', '=="LEFT_SERIAL"',
                 'uv/install.sh', 'uv sync --locked --inexact --extra yam', 'uv pip install', 'udevadm control'):
        assert text in out, out


def test_declining_installs_nothing(laptop):
    code, out = laptop.answer('')
    assert code == 1 and 'nothing was installed' in out and not laptop.calls('sudo')


def test_refuses_while_an_evaluation_is_running(laptop):
    laptop.tool('pgrep', 'exit 0')
    code, out = laptop.answer()
    assert code == 1 and 'Stop it first' in out and not laptop.calls('sudo')


@pytest.mark.parametrize('embodiment', ['so101', 'bi_so101'])
def test_so101_gets_no_yam_steps(tmp_path, embodiment):
    laptop = Laptop(tmp_path, embodiment)
    laptop.tool('uv', laptop.uv)
    code, out = laptop.answer('y')
    assert code == 0, out
    assert laptop.calls('uv')[1:] == ['uv sync --locked --inexact --extra so101 --extra gui --python 3.12 --managed-python']
    assert not laptop.calls('ip') and not laptop.calls('udevadm') and not list(laptop.rules.iterdir())


def test_so101_eef_control_gets_placo(tmp_path):
    laptop = Laptop(tmp_path, 'so101')
    laptop.installed()
    (laptop.client / 'configs/robot.so101.yaml').write_text('llm_control_mode: eef_delta_pose\n')
    (laptop.client / '.venv/site/placo.py').unlink()
    code, out = laptop.answer('y')
    assert code == 0 and '--extra so101-eef' in laptop.calls('uv')[0], out


def test_only_the_missing_part_is_installed(laptop):
    laptop.installed()
    (laptop.client / '.venv/site/i2rt.py').unlink()
    code, out = laptop.answer('y')
    assert code == 0 and len(laptop.calls('uv')) == 1 and 'i2rt @ git+' in laptop.calls('uv')[0], out
    assert not laptop.calls('sudo')


def test_i2rt_gets_the_headers_of_an_existing_system_python(laptop):
    laptop.installed()
    (laptop.client / '.venv/site/i2rt.py').unlink()
    (laptop.client / '.venv/site/sysconfig.py').write_text('def get_path(name): return "/nonexistent"\n')
    code, out = laptop.run()
    assert code == 1 and f'apt-get install -y python{sys.version_info[0]}.{sys.version_info[1]}-dev' in out, out


def test_a_capx_policy_server_keeps_capx(laptop):
    laptop.installed()
    (laptop.policy / '.venv/site/inspect_robots_capx.py').touch()
    (laptop.policy / '.venv/site/dream.py').unlink()
    assert laptop.answer('y')[0] == 0
    assert '--extra capx --extra dreamlabs' in laptop.calls('uv')[0]


def test_an_existing_can_rule_is_kept_under_any_name(laptop):
    laptop.installed()
    (laptop.rules / '99-yam-can.rules').rename(laptop.rules / '70-arms.rules')
    (laptop.rules / '70-arms.rules').write_text('SUBSYSTEM=="net", DRIVERS=="gs_usb", NAME="can_left"\n')
    code, out = laptop.run()
    assert code == 0 and not laptop.calls('sudo') and len(list(laptop.rules.iterdir())) == 2, out


def test_left_adapter_can_be_found_by_unplugging_the_right_one(laptop):
    laptop.installed()
    (laptop.rules / '99-yam-can.rules').unlink()
    laptop.adapter('can0', 'AAA')
    laptop.adapter('can1', 'BBB')

    def unplug():
        shutil.rmtree(laptop.sys / 'class/net/can0')
        return ''
    code, out = laptop.answer('y', unplug, '1')
    assert code == 0 and "Plug in the right arm's CAN adapter now" in out, out
    assert '=="BBB", NAME="can_left"' in (laptop.rules / '99-yam-can.rules').read_text()


@pytest.mark.parametrize('serials, choice', [(['AAA', 'AAA'], '1'), ([''], '1'), (['A', 'B', 'C'], '1'), ([], '1')])
def test_an_ambiguous_left_adapter_is_not_accepted(laptop, serials, choice):
    laptop.installed()
    (laptop.rules / '99-yam-can.rules').unlink()
    for i, serial in enumerate(serials):
        laptop.adapter(f'can{i}', serial)
    code, out = laptop.answer('y', choice, 'q')
    assert code == 1 and not laptop.calls('sudo'), out


def test_can_left_serial_must_be_attached(laptop):
    laptop.installed()
    (laptop.rules / '99-yam-can.rules').unlink()
    laptop.adapter('can0', 'AAA')
    code, out = laptop.answer('y', args=('--can-left-serial', 'TYPO'))
    assert code == 1 and '0 attached CAN adapters' in out and not laptop.calls('sudo')
    assert laptop.answer('y', args=('--can-left-serial', 'AAA'))[0] == 0


def test_a_failed_step_stops_and_the_next_run_continues(laptop):
    laptop.adapter('can0', 'AAA')
    laptop.tool('uv', laptop.uv)
    (laptop.root / 'uv-fails').touch()
    code, out = laptop.answer('y', '1')
    assert code == 1 and 'Policy Server packages: failed' in out and len(laptop.calls('uv')) == 1, out
    (laptop.root / 'uv-fails').unlink()
    laptop.log.write_text('')
    code, out = laptop.answer('y')
    assert code == 0 and not laptop.calls('sudo'), out


def test_missing_configs_and_keys_are_only_reported(laptop):
    laptop.installed()
    code, out = laptop.run()
    assert code == 0
    for name in ('robot.yam.yaml', 'key.secret', '.dreamlabs/credentials'):
        assert f'missing' in out and name in out, out
    assert not list(laptop.home.iterdir()) and not list((laptop.client / 'configs').iterdir())


def test_warns_about_a_usb_serial_in_the_camera_config(laptop):
    laptop.installed()
    camera = laptop.sys / 'bus/usb/devices/2-1'
    camera.mkdir()
    (camera / 'idVendor').write_text('8086\n')
    (camera / 'serial').write_text('123456789012\n')
    config = laptop.client / 'configs/robot.yam.yaml'
    config.write_text('cameras:\n  head_image: "999999999999"  # USB 123456789012\n')
    assert 'WARNING' not in laptop.run()[1]
    config.write_text('cameras:\n  head_image: "123456789012"\n')
    code, out = laptop.run()
    assert code == 0 and 'librealsense serial_number' in out, out


def test_the_launcher_runs_the_setup_first_unless_told_not_to(laptop):
    command = ['bash', str(REPO / 'scripts/run_nscc_eval.sh'), *laptop.command()[2:]]

    def launch(*args):
        r = subprocess.run([*command, *args], env=laptop.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        assert r.returncode == 1
        return r.stderr
    assert 'there is no terminal' in launch()
    assert 'there is no terminal' not in launch('--skip-setup')


def test_the_lock_covers_what_the_setup_installs():
    """`uv sync --locked` fails when an extra was added to pyproject.toml without running `uv lock`."""
    tomllib = pytest.importorskip('tomllib')
    extras = set(tomllib.loads((REPO / 'pyproject.toml').read_text())['project']['optional-dependencies'])
    packages = tomllib.loads((REPO / 'uv.lock').read_text())['package']
    client = next(p for p in packages if p['name'] == 'colosseum-client')
    assert extras == set(client['metadata']['provides-extras'])
    pinned = re.search(r'^REALSENSE_VERSION=(\S+)', SETUP.read_text(), re.M)[1]
    assert pinned in {p['version'] for p in packages if p['name'] == 'pyrealsense2'}
