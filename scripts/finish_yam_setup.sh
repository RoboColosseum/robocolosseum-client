#!/usr/bin/env bash
# One-time system setup for a YAM station that uses uv (.venv) environments. Asks for your sudo password.
# Taken from yam-station-setup/setup.sh, without its conda and RealSense Viewer steps. Never moves the arms.
#
#   Plug in ONLY the LEFT arm's CAN adapter, then:   bash scripts/finish_yam_setup.sh
#   When it says Done, plug in the right arm's adapter: it comes up as can_right by itself.
set -euo pipefail
CLIENT_DIR=${CLIENT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PATH=$HOME/.local/bin:$PATH
I2RT='i2rt @ git+https://github.com/i2rt-robotics/i2rt.git@120c3c81400171174604e503943f8d1ebc891058'
die() { echo "FAIL: $*" >&2; exit 1; }
can_adapters() { for n in /sys/class/net/*; do
  [ "$(basename "$(readlink -f "$n/device/driver" 2>/dev/null)")" = gs_usb ] && basename "$n"; done; true; }

mapfile -t found < <(can_adapters)
[ ${#found[@]} -eq 1 ] || die "plug in exactly ONE CAN adapter, the left arm's; found ${#found[@]}"
serial=$(udevadm info -q property -p "/sys/class/net/${found[0]}" | sed -n 's/^ID_SERIAL_SHORT=//p')
[ -n "$serial" ] || die "the CAN adapter reports no USB serial"

echo "== System packages"
sudo apt-get update -qq
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y build-essential ffmpeg

echo "== udev rules (left CAN adapter: $serial)"
sudo tee /etc/udev/rules.d/99-realsense-no-autosuspend.rules >/dev/null <<'EOF'
# Keep RealSense cameras out of USB autosuspend during long YAM trials.
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="8086", ATTR{idProduct}=="0b5b|0b07", TEST=="power/control", ATTR{power/control}="on"
EOF
sudo tee /etc/udev/rules.d/99-yam-can.rules >/dev/null <<EOF
# YAM CAN adapters (CANable gs_usb). Left arm adapter by USB serial; any other gs_usb adapter is the right arm.
SUBSYSTEM=="net", ACTION=="add", DRIVERS=="gs_usb", ENV{ID_SERIAL_SHORT}=="$serial", NAME="can_left", RUN+="/bin/sh -c '/usr/sbin/ip link set \$name type can bitrate 1000000 && /usr/sbin/ip link set \$name up'"
SUBSYSTEM=="net", ACTION=="add", DRIVERS=="gs_usb", ENV{ID_SERIAL_SHORT}!="$serial", NAME="can_right", RUN+="/bin/sh -c '/usr/sbin/ip link set \$name type can bitrate 1000000 && /usr/sbin/ip link set \$name up'"
EOF
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=8086 --action=add || true
sudo ip link set "${found[0]}" down
[ "${found[0]}" = can_left ] || sudo ip link set "${found[0]}" name can_left
sudo ip link set can_left type can bitrate 1000000
sudo ip link set can_left up

echo "== I2RT arm SDK"
uv pip install --python "$CLIENT_DIR/.venv/bin/python" --build-constraint <(echo 'scikit-build-core<0.10') "$I2RT"
"$CLIENT_DIR/.venv/bin/python" -c 'import i2rt, pyrealsense2; from colosseum_client.robots import yam; print("imports ok")'
echo "Done. Now plug in the right arm's CAN adapter."
