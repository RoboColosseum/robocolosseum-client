#!/usr/bin/env bash
# Install what a station laptop (Ubuntu) needs before scripts/run_nscc_eval.sh can start. That script runs this
# first, every time; when nothing is missing it returns at once and prints nothing. It can also be run by itself:
#
#   bash scripts/setup_station.sh -e yam
#
# It lists what is missing and asks before it installs anything; sudo asks for your password itself. Without a
# terminal it only prints the commands and fails. After a failed step, fix the cause and run it again.
#
#   every robot   apt packages (compiler, ffmpeg, ...), uv in ~/.local/bin, both .venv folders
#   YAM only      I2RT arm SDK, RealSense and CAN udev rules (can_left, can_right at 1 Mbit/s)
#
# For the CAN rule you choose which adapter is the LEFT arm's. An existing CAN rule is never changed.
# It never moves the arms. Station configs, gripper calibration and keys are only reported when missing.
#
# Options:
#   -e, --embodiment so101|yam|bi_so101   robot on this laptop (required)
#   --policy-dir DIR             Policy Server checkout (default: robocolosseum-policy-server next to the Client)
#   --client-dir DIR             client checkout (default: the checkout this script is in)
#   --server-config FILE         Policy Server config, relative to --policy-dir
#   --robot-config FILE          client config, relative to --client-dir
#   --can-left-serial SERIAL     USB serial of the left arm's CAN adapter, instead of choosing it from a list
set -eo pipefail

I2RT='i2rt @ git+https://github.com/i2rt-robotics/i2rt.git@120c3c81400171174604e503943f8d1ebc891058'
REALSENSE_VERSION=2.56.5.9235   # uv.lock's version for Python 3.12+ on x86_64
SYS=${STATION_SYS_DIR:-/sys}    # the tests point these two at stand-ins
RULES=${STATION_RULES_DIR:-/etc/udev/rules.d}
CAN_RULE=$RULES/99-yam-can.rules
REALSENSE_RULE=$RULES/99-realsense-no-autosuspend.rules

die() { echo "ERROR: $*" >&2; exit 1; }
q() { printf '%q' "$1"; }

EMBODIMENT=""
SERVER_CONFIG=""
ROBOT_CONFIG=""
LEFT_SERIAL=""
CLIENT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
POLICY_DIR="$(dirname "$CLIENT_DIR")/robocolosseum-policy-server"
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit 0 ;;
    esac
    [ -n "${2:-}" ] || die "$1 needs a value, or is unknown (see --help)"
    case "$1" in
        -e|--embodiment) EMBODIMENT=$2 ;;
        --policy-dir) POLICY_DIR=$2 ;;
        --client-dir) CLIENT_DIR=$2 ;;
        --server-config) SERVER_CONFIG=$2 ;;
        --robot-config) ROBOT_CONFIG=$2 ;;
        --can-left-serial) LEFT_SERIAL=$2 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
    shift 2
done
case "$EMBODIMENT" in so101|yam|bi_so101) ;; *) die "-e must be so101, yam or bi_so101" ;; esac
[ "$(uname -s)" = Linux ] || { echo "NOTE: not Linux, so the station setup is skipped."; exit 0; }
POLICY_DIR=$(cd "$POLICY_DIR" 2>/dev/null && pwd) || die "no Policy Server checkout; clone it next to the Client or pass --policy-dir"
CLIENT_DIR=$(cd "$CLIENT_DIR" 2>/dev/null && pwd) || die "no such Client checkout; check --client-dir"
SERVER_CONFIG=$POLICY_DIR/${SERVER_CONFIG:-configs/local-runtime-${EMBODIMENT//_/-}.yaml}
ROBOT_CONFIG=$CLIENT_DIR/${ROBOT_CONFIG:-configs/robot.$EMBODIMENT.yaml}
POLICY_PY=$POLICY_DIR/.venv/bin/python
CLIENT_PY=$CLIENT_DIR/.venv/bin/python
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$PATH:$HOME/.local/bin" ;; esac

# ---------- what is missing ----------
# Only looks for the packages, which is fast; it does not import them.
missing_modules() {   # missing_modules CHECKOUT MODULE...
    local dir=$1
    shift
    (cd "$dir" && .venv/bin/python -c '
import importlib.util, sys
print(*[m for m in sys.argv[1:] if importlib.util.find_spec(m) is None])' "$@" 2>/dev/null) || echo "a working Python"
}
policy_missing() {
    if [ ! -x "$POLICY_PY" ] || [ ! -x "$POLICY_DIR/.venv/bin/colosseum-policy-local" ]; then echo ".venv"; return; fi
    missing_modules "$POLICY_DIR" colosseum_policy_server inspect_robots_agent dream   # dream: dreamlabs-client
}
client_missing() {
    local modules=(colosseum_client fastapi uvicorn anthropic) out version
    if [ ! -x "$CLIENT_PY" ]; then echo ".venv"; return; fi
    case "$EMBODIMENT" in
        yam) modules+=(pyrealsense2) ;;
        *) modules+=(lerobot scservo_sdk)
           "$CLIENT_PY" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo "Python 3.12"; return; } ;;
    esac
    [ "$CLIENT_EXTRA" != so101-eef ] || modules+=(placo)
    out=$(missing_modules "$CLIENT_DIR" "${modules[@]}")
    if [ -z "$out" ] && [ "$EMBODIMENT" = yam ]; then
        version=$("$CLIENT_PY" -c '
import importlib.metadata as m, platform, sys
if sys.version_info >= (3, 12) and platform.machine() == "x86_64": print(m.version("pyrealsense2"))' 2>/dev/null || true)
        [ -z "$version" ] || [ "$version" = "$REALSENSE_VERSION" ] || out="pyrealsense2 $REALSENSE_VERSION (now $version)"
    fi
    echo "$out"
}
i2rt_missing() { [ -x "$CLIENT_PY" ] || { echo i2rt; return; }; missing_modules "$CLIENT_DIR" i2rt; }

CLIENT_EXTRA=$EMBODIMENT
[ "$EMBODIMENT" != bi_so101 ] || CLIENT_EXTRA=so101
if [ "$EMBODIMENT" != yam ] && grep -Eqs "^llm_control_mode:[[:space:]]*[\"']?eef_delta_pose" "$ROBOT_CONFIG"; then
    CLIENT_EXTRA=so101-eef
fi
POLICY_TODO=$(policy_missing)
CLIENT_TODO=$(client_missing)
I2RT_TODO=""
RULE_TODO=0
CAN_TODO=0
if [ "$EMBODIMENT" = yam ]; then
    I2RT_TODO=$(i2rt_missing)
    # Any rule for the same devices counts, whatever its file is called.
    [ -e "$REALSENSE_RULE" ] || grep -Eqs '8086.*power/control' "$RULES"/*.rules || RULE_TODO=1
    [ -e "$CAN_RULE" ] || grep -Eqs '^[^#]*(gs_usb|NAME="can)' "$RULES"/*.rules || CAN_TODO=1
fi
APT=()
UV_TODO=0
command -v ffmpeg >/dev/null || APT+=(ffmpeg)
command -v curl >/dev/null || APT+=(curl)
command -v python3 >/dev/null || APT+=(python3)
if [ -n "$POLICY_TODO$CLIENT_TODO$I2RT_TODO" ]; then
    { command -v g++ && command -v make; } >/dev/null || APT+=(build-essential)
    command -v git >/dev/null || APT+=(git)
    if [ -n "$I2RT_TODO" ] && [ -x "$CLIENT_PY" ]; then   # its build needs the headers of the Python in .venv
        # shellcheck disable=SC2207
        APT+=($("$CLIENT_PY" -c '
import os, sys, sysconfig
if not os.path.exists(os.path.join(sysconfig.get_path("include"), "Python.h")):
    print("python%d.%d-dev" % sys.version_info[:2])' 2>/dev/null || true))
    fi
    command -v uv >/dev/null || UV_TODO=1
fi

# ---------- never created here, only reported ----------
report() {
    local usb serial
    [ -f "$ROBOT_CONFIG" ] || echo "NOTE: missing $ROBOT_CONFIG: copy its .example and fill in this station's values."
    if { [ ! -f "$SERVER_CONFIG" ] || grep -q '^key_server:' "$SERVER_CONFIG"; } && [ ! -f "$HOME/.config/colosseum/key.secret" ]; then
        echo "NOTE: missing ~/.config/colosseum/key.secret, which the LLM key server needs (Policy Server docs/key-server.md)."
    fi
    if { [ ! -f "$SERVER_CONFIG" ] || grep -Eq '^[^#]*dreamlabs' "$SERVER_CONFIG"; } \
        && [ -z "${DREAM_API_KEY:-}" ] && [ ! -f "$HOME/.dreamlabs/credentials" ]; then
        echo "NOTE: missing ~/.dreamlabs/credentials; Dream-1 needs it unless its key comes from the key server."
    fi
    [ "$EMBODIMENT" = yam ] && [ -f "$ROBOT_CONFIG" ] || return 0
    # USB shows a RealSense's ASIC serial, but the driver opens cameras by librealsense's serial_number.
    for usb in "$SYS"/bus/usb/devices/*; do
        [ "$(cat "$usb/idVendor" 2>/dev/null)" = 8086 ] || continue
        serial=$(cat "$usb/serial" 2>/dev/null) || continue
        [ -n "$serial" ] && grep -Eq "^[^#]*[^[:alnum:]]$serial([^[:alnum:]]|\$)" "$ROBOT_CONFIG" || continue
        echo "WARNING: $ROBOT_CONFIG has $serial, a camera's USB (ASIC) serial. It needs the librealsense serial_number; list both with:"
        echo "  $(q "$CLIENT_PY") -c 'import pyrealsense2 as rs; [print(d.get_info(rs.camera_info.name), \"use\", d.get_info(rs.camera_info.serial_number), \"not\", d.get_info(rs.camera_info.asic_serial_number)) for d in rs.context().query_devices()]'"
    done
}

if [ -z "$POLICY_TODO$CLIENT_TODO$I2RT_TODO" ] && [ ${#APT[@]} -eq 0 ] && [ "$RULE_TODO$CAN_TODO" = 00 ]; then
    report
    exit 0
fi

# ---------- the steps ----------
realsense_rule() {
    cat <<'EOF'
# Keep RealSense cameras out of USB autosuspend during long YAM trials.
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="8086", ATTR{idProduct}=="0b5b|0b07", TEST=="power/control", ATTR{power/control}="on"
EOF
}
can_rule() {   # can_rule LEFT_SERIAL
    cat <<EOF
# YAM CAN adapters (CANable gs_usb). Left arm adapter by USB serial; any other gs_usb adapter is the right arm.
SUBSYSTEM=="net", ACTION=="add", DRIVERS=="gs_usb", ENV{ID_SERIAL_SHORT}=="$1", NAME="can_left", RUN+="/bin/sh -c '/usr/sbin/ip link set \$name type can bitrate 1000000 && /usr/sbin/ip link set \$name up'"
SUBSYSTEM=="net", ACTION=="add", DRIVERS=="gs_usb", ENV{ID_SERIAL_SHORT}!="$1", NAME="can_right", RUN+="/bin/sh -c '/usr/sbin/ip link set \$name type can bitrate 1000000 && /usr/sbin/ip link set \$name up'"
EOF
}
policy_extra() {   # [agent] and [capx] exclude each other: keep the one that is installed
    if [ -x "$POLICY_PY" ] && [ -z "$(missing_modules "$POLICY_DIR" inspect_robots_capx)" ]; then echo capx; else echo agent; fi
}
POLICY_SYNC=(uv sync --locked --inexact --extra "$(policy_extra)" --extra dreamlabs)
CLIENT_SYNC=(uv sync --locked --inexact --extra "$CLIENT_EXTRA" --extra gui)
# An existing .venv keeps its Python, as another one would recreate it. A new one gets uv's own Python: it has the
# headers that I2RT's build needs, which Ubuntu's python3 does not.
case "$CLIENT_TODO" in .venv|"Python 3.12") CLIENT_SYNC+=(--python 3.12 --managed-python) ;; esac
# A sync can change packages that I2RT shares, so I2RT's requirements are checked again after it.
if [ "$EMBODIMENT" = yam ] && [ -n "$CLIENT_TODO" ]; then I2RT_TODO=${I2RT_TODO:-its requirements}; fi

echo "This station ($EMBODIMENT) is missing software. To install:"
[ ${#APT[@]} -eq 0 ] || echo "  - system packages, with sudo apt-get: ${APT[*]}"
[ "$RULE_TODO" -eq 0 ] || echo "  - $REALSENSE_RULE, with sudo: keeps the cameras awake"
[ "$CAN_TODO" -eq 0 ] || echo "  - $CAN_RULE, with sudo: names the CAN adapters can_left and can_right and starts them"
[ "$UV_TODO" -eq 0 ] || echo "  - uv, from https://astral.sh/uv, in ~/.local/bin"
[ -z "$POLICY_TODO" ] || echo "  - Policy Server packages in $POLICY_DIR/.venv (missing: $POLICY_TODO)"
[ -z "$CLIENT_TODO" ] || echo "  - Client packages in $CLIENT_DIR/.venv (missing: $CLIENT_TODO)"
[ "$CLIENT_TODO" != "Python 3.12" ] || echo "    (that .venv is recreated: packages you added to it are removed)"
[ -z "$I2RT_TODO" ] || echo "  - I2RT arm SDK in $CLIENT_DIR/.venv (missing: $I2RT_TODO)"

if [ ! -t 0 ]; then
    {
        echo
        echo "ERROR: there is no terminal to confirm this on, so nothing was installed. Run this in a terminal:"
        echo "  bash $(q "$CLIENT_DIR/scripts/setup_station.sh") -e $EMBODIMENT --client-dir $(q "$CLIENT_DIR") --policy-dir $(q "$POLICY_DIR")"
        echo "or these commands yourself:"
        [ ${#APT[@]} -eq 0 ] || echo "sudo apt-get update && sudo apt-get install -y ${APT[*]}"
        if [ "$RULE_TODO" -eq 1 ]; then echo "sudo tee $REALSENSE_RULE <<'EOF'"; realsense_rule; echo EOF; fi
        if [ "$CAN_TODO" -eq 1 ]; then
            [ -n "$LEFT_SERIAL" ] || echo "# LEFT_SERIAL: with only the left arm's adapter plugged in, ID_SERIAL_SHORT in: udevadm info /sys/class/net/can0"
            echo "sudo tee $CAN_RULE <<'EOF'"; can_rule "${LEFT_SERIAL:-LEFT_SERIAL}"; echo EOF
        fi
        [ "$RULE_TODO$CAN_TODO" = 00 ] || echo "sudo udevadm control --reload-rules   # then replug the cameras and CAN adapters"
        [ "$UV_TODO" -eq 0 ] || echo "curl -LsSf https://astral.sh/uv/install.sh | sh"
        [ -z "$POLICY_TODO" ] || echo "cd $(q "$POLICY_DIR") && ${POLICY_SYNC[*]}"
        [ -z "$CLIENT_TODO" ] || echo "cd $(q "$CLIENT_DIR") && ${CLIENT_SYNC[*]}"
        [ -z "$I2RT_TODO" ] || echo "uv pip install --python $(q "$CLIENT_PY") --build-constraint <(echo 'scikit-build-core<0.10') '$I2RT'"
    } >&2
    exit 1
fi
# Replacing packages, or restarting CAN, under a running evaluation could stop it with the arms raised.
if pgrep -f 'eval_gui[.]py|colosseum-robot|colosseum-policy-local' >/dev/null; then
    die "an evaluation setup is running on this laptop. Stop it first; nothing was installed."
fi
[ "$CAN_TODO" -eq 0 ] || echo "Starting the CAN adapters interrupts them: no other program may be using the arms."
read -r -p "Install these now? [y/N] " answer || answer=""
case "$answer" in y|Y|yes|YES) ;; *) die "nothing was installed. run_nscc_eval.sh --skip-setup starts without this setup." ;; esac

# ---------- which CAN adapter is the left arm's ----------
NAMES=()
SERIALS=()
scan_can() {
    local dev serial
    NAMES=()
    SERIALS=()
    for dev in "$SYS"/class/net/*; do
        [ "$(basename "$(readlink -f "$dev/device/driver" 2>/dev/null)")" = gs_usb ] || continue
        serial=$(udevadm info -q property -p "$dev" | sed -n 's/^ID_SERIAL_SHORT=//p') || true
        NAMES+=("$(basename "$dev")")
        SERIALS+=("$serial")
    done
}
check_left() {   # check_left SERIAL: exactly one attached adapter has it, and there are at most two
    local s n=0
    case "$1" in ''|*[!A-Za-z0-9._-]*) echo "That adapter has no usable USB serial."; return 1 ;; esac
    for s in "${SERIALS[@]}"; do [ "$s" != "$1" ] || n=$((n + 1)); done
    [ "$n" -eq 1 ] || { echo "$n attached CAN adapters have the serial $1; exactly one must."; return 1; }
    [ ${#NAMES[@]} -le 2 ] || { echo "${#NAMES[@]} CAN adapters are attached; leave only the two arms'."; return 1; }
}
if [ "$CAN_TODO" -eq 1 ]; then
    scan_can
    if [ -n "$LEFT_SERIAL" ]; then check_left "$LEFT_SERIAL" || die "--can-left-serial was not accepted; nothing was installed"; fi
    while [ -z "$LEFT_SERIAL" ]; do
        echo "CAN adapters attached:"
        [ ${#NAMES[@]} -gt 0 ] || echo "  none"
        for i in "${!NAMES[@]}"; do echo "  $((i + 1))) ${NAMES[i]}, USB serial ${SERIALS[i]:-unknown}"; done
        echo "Which is the LEFT arm's? If unsure, unplug the right arm's adapter and press Enter to look again."
        read -r -p "Number, Enter to look again, or q to stop: " answer || answer=q
        case "$answer" in
            q|Q) die "stopped; nothing was installed" ;;
            [1-9]) serial=${SERIALS[answer - 1]:-}
                   if check_left "$serial"; then LEFT_SERIAL=$serial; fi ;;
            *) scan_can ;;
        esac
    done
fi

# ---------- install; sudo steps first, while you are at the keyboard ----------
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
step() {   # step WHAT COMMAND...
    echo "== $1"
    "${@:2}" || die "$1: failed, see above. Fix the cause and run the same command again; finished steps are skipped."
}
install_apt() {
    sudo apt-get update -qq && sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y "${APT[@]}"
}
install_realsense_rule() {
    realsense_rule > "$TMP/realsense" && sudo install -m 644 "$TMP/realsense" "$REALSENSE_RULE" \
        && sudo udevadm control --reload-rules || return 1
    sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=8086 --action=add \
        || echo "NOTE: replug the cameras to apply the rule."
}
install_can_rule() {
    [ ! -e "$CAN_RULE" ] || { echo "$CAN_RULE exists now; it is not changed"; return 1; }
    can_rule "$LEFT_SERIAL" > "$TMP/can" && sudo install -m 644 "$TMP/can" "$CAN_RULE" && sudo udevadm control --reload-rules
}
start_can() {   # what the rule does when an adapter is plugged in, for those that already are
    local i name
    scan_can
    # Through temporary names, in case the two are swapped now.
    for i in "${!NAMES[@]}"; do
        sudo ip link set "${NAMES[i]}" down && sudo ip link set "${NAMES[i]}" name "setup_can$i" || return 1
    done
    for i in "${!NAMES[@]}"; do
        name=can_right
        [ "${SERIALS[i]}" != "$LEFT_SERIAL" ] || name=can_left
        sudo ip link set "setup_can$i" name "$name" && sudo ip link set "$name" type can bitrate 1000000 \
            && sudo ip link set "$name" up || return 1
    done
}
install_uv() {
    curl -LsSf https://astral.sh/uv/install.sh -o "$TMP/uv.sh" \
        && UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh "$TMP/uv.sh" && command -v uv >/dev/null
}
sync_policy() { (cd "$POLICY_DIR" && "${POLICY_SYNC[@]}"); }
sync_client() { (cd "$CLIENT_DIR" && "${CLIENT_SYNC[@]}"); }
install_i2rt() {
    # Its ruckig source build needs this constraint (docs/yam.md).
    echo 'scikit-build-core<0.10' > "$TMP/constraint" \
        && uv pip install --python "$CLIENT_PY" --build-constraint "$TMP/constraint" "$I2RT"
}

[ ${#APT[@]} -eq 0 ] || step "System packages" install_apt
[ "$RULE_TODO" -eq 0 ] || step "RealSense udev rule" install_realsense_rule
if [ "$CAN_TODO" -eq 1 ]; then
    step "CAN udev rule (left adapter: $LEFT_SERIAL)" install_can_rule
    echo "== Start the CAN adapters"
    start_can || die "the CAN rule is installed, but the adapters did not start. Unplug both and plug them in again, then rerun."
    [ ${#NAMES[@]} -eq 2 ] || echo "Plug in the right arm's CAN adapter now: it comes up as can_right by itself."
fi
[ "$UV_TODO" -eq 0 ] || step "uv" install_uv
[ -z "$POLICY_TODO" ] || step "Policy Server packages" sync_policy
[ -z "$CLIENT_TODO" ] || step "Client packages" sync_client
[ -z "$I2RT_TODO" ] || step "I2RT arm SDK (compiles; takes a few minutes)" install_i2rt

left="$(policy_missing)$(client_missing)"
[ "$EMBODIMENT" != yam ] || left+=$(i2rt_missing)
[ -z "$left" ] || die "the installs finished, but this is still missing: $left"
echo "Station setup done."
report
