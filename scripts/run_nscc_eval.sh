#!/usr/bin/env bash
# Run an evaluation on this laptop with the VLAs served from NSCC: the five relays, the local Policy
# Server, then the web GUI (http://127.0.0.1:8770). Ctrl-C stops everything. Start the robot's NSCC
# job first (TUNNEL=tailscale). It uses the Client checkout it is in and the robocolosseum-policy-server
# folder next to that checkout; both need their own .venv (a conda environment is not used).
# Nothing starts until the installation is verified: both .venv folders, the packages this robot needs,
# and both configs. All problems are listed together, each with its fix; nothing is installed for you.
# Trouble with the LLM key server is only a warning, as the VLAs run without it.
# On YAM it also relays 127.0.0.1:9160 and 9161 to the Praxis and Optimist services on the GPU host
# ($TS_HOST, same ports), which run outside the NSCC job: their status is reported, but the script
# does not wait for them.
#
#   bash scripts/run_nscc_eval.sh                  # this station's policies only
#   bash scripts/run_nscc_eval.sh --mixed-open     # also allow remote inference (mixed Open Track)
#   bash scripts/run_nscc_eval.sh --check          # only check the installation, start nothing
#   bash scripts/run_nscc_eval.sh --offline        # no Router, nothing uploaded (testing only)
#   bash scripts/run_nscc_eval.sh --offline --server-config configs/local-runtime-yam-astar.yaml
#                                                      # offline test drive with another Policy Server config
#
# Offline, A and B are picked at random from offline_policies in the robot config, or from every local
# VLA without it. An LLM must be listed there, and its key must work on the Setup page.
#   bash scripts/run_nscc_eval.sh -e so101
#
# --mixed-open: the Router picks A and B from one Open Track pool, and each runs on this station's
# Policy Server or on a connected remote worker (colosseum-robot --mixed-open). The GUI then shows a
# "Mixed pool" switch in its header to go back to local-only for an evaluation.
#
# Options:
#   -e, --embodiment so101|yam|bi_so101   robot on this laptop (default: the only configs/robot.<embodiment>.yaml)
#   --check                      check the installation and exit: 0 if complete, 1 if not. Ports in use and
#                                an unreachable NSCC job are only noted. Combines with the other options
#   --mixed-open, --mix-open     allow remote inference: mixed Open Track through the Router
#   --offline                    no Router, nothing uploaded (testing only)
#   --policy-dir DIR             Policy Server checkout (default: robocolosseum-policy-server next to the Client)
#   --client-dir DIR             client checkout (default: the checkout this script is in)
#   --wait SECONDS               how long to wait for the models (default: 300)
#   --no-sam3                    job started without sam3: don't wait for it
#   --server-config FILE         Policy Server config, relative to --policy-dir
#                                (default: configs/local-runtime-<embodiment>.yaml)
#   --robot-config FILE          client config, relative to --client-dir
#                                (default: configs/robot.<embodiment>.yaml)
#   --keep-days N                delete local evaluations not touched for N days at start (default: 7;
#                                0 keeps all); those waiting for review, submission or upload stay
# Environment: TS_HOST (default colosseum-<embodiment>).
# LLM keys: entered and checked on the GUI's Setup page (kept in robocolosseum-client/local/llm-keys.env).
# Logs: robocolosseum-client/local/logs/nscc-<embodiment>/
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

die() { echo "ERROR: $*" >&2; exit 1; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; }
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
healthy() {
    local reply
    reply=$(curl -s -m 5 "http://127.0.0.1:$1/healthz" 2>/dev/null || true)
    case "$reply" in *'"ok"'*) return 0 ;; *) return 1 ;; esac
}
sam3_up() { curl -sf -m 5 -o /dev/null "$SAM3_URL/openapi.json"; }   # SAM3 has no /healthz

EMBODIMENT=""
CHECK=0
MIXED=0
OFFLINE=0
SERVER_CONFIG=""
ROBOT_CONFIG=""
KEEP_DAYS=""
WAIT=300
USE_SAM3=1
CLIENT_DIR=$(dirname "$SCRIPT_DIR")
POLICY_DIR="$(dirname "$CLIENT_DIR")/robocolosseum-policy-server"
while [ $# -gt 0 ]; do
    case "$1" in
        -e|--embodiment|--policy-dir|--client-dir|--wait|--server-config|--robot-config|--keep-days)
            [ -n "${2:-}" ] || die "$1 needs a value (see --help)" ;;
    esac
    case "$1" in
        -e|--embodiment) EMBODIMENT=$2; shift 2 ;;
        --check) CHECK=1; shift ;;
        --mixed-open|--mix-open) MIXED=1; shift ;;
        --offline) OFFLINE=1; shift ;;
        --policy-dir) POLICY_DIR=$2; shift 2 ;;
        --client-dir) CLIENT_DIR=$2; shift 2 ;;
        --wait) WAIT=$2; shift 2 ;;
        --no-sam3) USE_SAM3=0; shift ;;
        --server-config) SERVER_CONFIG=$2; shift 2 ;;
        --robot-config) ROBOT_CONFIG=$2; shift 2 ;;
        --keep-days) KEEP_DAYS=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option: $1" ;;
    esac
done
if [ -z "$EMBODIMENT" ]; then
    found=()
    for e in yam so101 bi_so101; do [ -f "$CLIENT_DIR/configs/robot.$e.yaml" ] && found+=("$e"); done
    [ ${#found[@]} -eq 1 ] || die "pass -e: found configs/robot.<embodiment>.yaml for: ${found[*]:-none}"
    EMBODIMENT=${found[0]}
fi
[ "$MIXED" -eq 0 ] || [ "$OFFLINE" -eq 0 ] \
    || die "--mixed-open and --offline cannot be combined (remote inference goes through the Router)"

# Ports and model order match the NSCC job's MODELS (robocolosseum-host/nscc_pbs_remote_inference/README.md).
# Both jobs run SAM3 as a sixth family on the port after the five VLAs; it needs no relay.
# EXTRA_RELAYS: "local_port:remote_port:label:timeout_s" for services on $TS_HOST outside the NSCC job.
# Both wait 120 s, like the Policy Server.
EXTRA_RELAYS=()
case "$EMBODIMENT" in
    so101) REMOTE_BASE=9101; LOCAL_BASE=9201; JOB_MODELS=molmoact2:pi05:groot:g05:lingbot:sam3
           MODELS=(MolmoAct2 pi0.5 "GR00T N1.7" G05 LingBot) ;;
    yam)   REMOTE_BASE=9111; LOCAL_BASE=9211; JOB_MODELS=molmoact2:pi05:groot:lingbot:g05:sam3
           MODELS=(MolmoAct2 pi0.5 "GR00T N1.7" LingBot G05)
           EXTRA_RELAYS=("9160:9160:Praxis:120" "9161:9161:Optimist:120") ;;
    bi_so101) ;;   # LLMs and Dream-1 only: no NSCC job, no relays
    *) usage >&2; die "-e must be so101, yam or bi_so101" ;;
esac
case "$WAIT" in ''|*[!0-9]*) die "--wait must be a number of seconds" ;; esac
case "$KEEP_DAYS" in *[!0-9]*) die "--keep-days must be a number of days" ;; esac
if [ "$USE_SAM3" -eq 0 ]; then JOB_MODELS=${JOB_MODELS%:sam3}; fi

TS_HOST=${TS_HOST:-colosseum-$EMBODIMENT}
SAM3_URL=http://$TS_HOST:$((REMOTE_BASE + 5))
SERVER_CONFIG=${SERVER_CONFIG:-configs/local-runtime-${EMBODIMENT//_/-}.yaml}
ROBOT_CONFIG=${ROBOT_CONFIG:-configs/robot.$EMBODIMENT.yaml}

# ---------- checks ----------
# Collect every problem, then report them together. Nothing is started, installed or created here.
PROBLEMS=0
REPORT=""
problem() {   # problem WHAT FIX...: each FIX is one line, a command to paste where there is one
    PROBLEMS=$((PROBLEMS + 1))
    REPORT+=$'\n'"$PROBLEMS. $1"$'\n'
    shift
    local fix
    for fix in "$@"; do REPORT+="     $fix"$'\n'; done
}
not_ready() {   # like problem, for what changes from run to run: --check only notes it
    if [ "$CHECK" -eq 1 ]; then echo "NOTE: $1"; else problem "$@"; fi
}
key_device() {   # key_device CONFIG: the key_server.device_id of a Policy Server config, if it has one
    awk '/^[^[:space:]#]/ { found = /^key_server:/ } found && $1 == "device_id:" { print $2; exit }' "$1" | tr -d "\"'"
}
q() { printf '%q' "$1"; }
import_error() {   # import_error DIR PYTHON MODULE: prints why MODULE does not import; nothing if it does
    local out
    if ! out=$(cd "$1" && "$2" -c 'import importlib, sys; importlib.import_module(sys.argv[1])' "$3" 2>&1 >/dev/null); then
        out=$(printf '%s\n' "$out" | tail -n 1)
        echo "${out:-the import crashed}"
    fi
}

POLICY_OK=0
CLIENT_OK=0
if dir=$(cd "$POLICY_DIR" 2>/dev/null && pwd); then
    POLICY_DIR=$dir
    POLICY_OK=1
else
    problem "No Policy Server checkout at $POLICY_DIR. Pass --policy-dir if it is elsewhere, or:" \
        "git clone https://github.com/RoboColosseum/robocolosseum-policy-server.git $(q "$POLICY_DIR")"
fi
CLIENT_DIR=$(cd "$CLIENT_DIR" 2>/dev/null && pwd) || die "no such Client checkout; check --client-dir"
RELAY=$POLICY_DIR/scripts/policy_server_relay.py
POLICY_BIN=$POLICY_DIR/.venv/bin/colosseum-policy-local
POLICY_PY=$POLICY_DIR/.venv/bin/python
CLIENT_PY=$CLIENT_DIR/.venv/bin/python
LOG_DIR=$CLIENT_DIR/local/logs/nscc-$EMBODIMENT
IN_POLICY="cd $(q "$POLICY_DIR") &&"
IN_CLIENT="cd $(q "$CLIENT_DIR") &&"

for tool in python3 curl; do
    command -v "$tool" >/dev/null || problem "$tool is not installed" "sudo apt-get install -y $tool"
done

# Policy Server
if [ "$POLICY_OK" -eq 1 ]; then
    [ -f "$RELAY" ] || problem "Missing $RELAY: the Policy Server checkout is too old" "$IN_POLICY git pull --ff-only"
    # --inexact keeps packages that were installed separately.
    policy_sync="$IN_POLICY uv sync --locked --inexact --extra agent --extra dreamlabs"
    if [ ! -x "$POLICY_BIN" ] || [ ! -x "$POLICY_PY" ]; then
        POLICY_OK=0
        problem "The Policy Server is not installed: missing $POLICY_BIN" "$policy_sync"
    else
        err=$(import_error "$POLICY_DIR" "$POLICY_PY" colosseum_policy_server.local_runtime)
        if [ -n "$err" ]; then
            POLICY_OK=0
            problem "The Policy Server's .venv is incomplete: $err" "$policy_sync"
        fi
    fi
    if [ ! -f "$POLICY_DIR/$SERVER_CONFIG" ]; then
        if [ -f "$POLICY_DIR/$SERVER_CONFIG.example" ]; then
            fixes=("$IN_POLICY cp $(q "$SERVER_CONFIG.example") $(q "$SERVER_CONFIG")")
            [ -z "$(key_device "$POLICY_DIR/$SERVER_CONFIG.example")" ] \
                || fixes+=("then set key_server.device_id in it to this station's registered ID")
            problem "Missing Policy Server config $POLICY_DIR/$SERVER_CONFIG. Copy the example, then fill in this station's values:" \
                "${fixes[@]}"
        else
            problem "Missing Policy Server config $POLICY_DIR/$SERVER_CONFIG, and it has no .example." \
                "Pass --server-config, or update the checkout: $IN_POLICY git pull --ff-only"
        fi
    fi
fi

# Client: the GUI's packages and this robot's drivers. I2RT is not in the yam extra (docs/yam.md).
CLIENT_MODULES=(colosseum_client fastapi uvicorn anthropic)
CLIENT_EXTRA=so101
UV_PYTHON_ARG=" --python 3.12"   # LeRobot needs 3.12 or newer
case "$EMBODIMENT" in
    yam) CLIENT_MODULES+=(pyrealsense2); CLIENT_EXTRA=yam; UV_PYTHON_ARG="" ;;
    so101|bi_so101) CLIENT_MODULES+=(lerobot.robots.so_follower scservo_sdk pyrealsense2) ;;
esac
if grep -Eqs "^llm_control_mode:[[:space:]]*[\"']?eef_delta_pose" "$CLIENT_DIR/$ROBOT_CONFIG"; then
    CLIENT_MODULES+=(placo)   # SO-101 EEF control solves IK with Placo
    CLIENT_EXTRA=so101-eef
fi
client_sync="$IN_CLIENT uv sync$UV_PYTHON_ARG --inexact --extra $CLIENT_EXTRA --extra gui"
install_i2rt="$IN_CLIENT uv pip install --python .venv/bin/python --build-constraint <(echo 'scikit-build-core<0.10') 'i2rt @ git+https://github.com/i2rt-robotics/i2rt.git@120c3c81400171174604e503943f8d1ebc891058'"
if [ ! -x "$CLIENT_PY" ]; then
    fixes=("$client_sync")
    [ "$EMBODIMENT" != yam ] || fixes+=("$install_i2rt")
    problem "The Client is not installed: missing $CLIENT_PY" "${fixes[@]}"
elif [ "$EMBODIMENT" != yam ] && ! "$CLIENT_PY" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    problem "The Client's .venv is older than Python 3.12, which LeRobot needs" "$client_sync"
else
    CLIENT_OK=1
    missing=""
    for module in "${CLIENT_MODULES[@]}"; do
        err=$(import_error "$CLIENT_DIR" "$CLIENT_PY" "$module")
        [ -n "$err" ] || continue
        missing+=$'\n'"     - $module: $err"
        [ "$module" != colosseum_client ] || CLIENT_OK=0
    done
    # Not "uv sync" here: without --inexact it would remove I2RT.
    [ -z "$missing" ] || problem "Packages that do not import in the Client's .venv:$missing"$'\n'"   Install them:" \
        "$IN_CLIENT uv pip install --python .venv/bin/python -e '.[$CLIENT_EXTRA,gui]'"
    if [ "$EMBODIMENT" = yam ]; then
        err=$(import_error "$CLIENT_DIR" "$CLIENT_PY" i2rt.robots.get_robot)
        [ -z "$err" ] || problem "The I2RT arm SDK does not import in the Client's .venv: $err"$'\n'"   It is installed separately, and a plain 'uv sync' removes it:" \
            "$install_i2rt"
    fi
fi
if [ ! -f "$CLIENT_DIR/$ROBOT_CONFIG" ]; then
    if [ -f "$CLIENT_DIR/$ROBOT_CONFIG.example" ]; then
        problem "Missing robot config $CLIENT_DIR/$ROBOT_CONFIG. Copy the example, then fill in this station's values:" \
            "$IN_CLIENT cp $(q "$ROBOT_CONFIG.example") $(q "$ROBOT_CONFIG")"
    else
        problem "Missing robot config $CLIENT_DIR/$ROBOT_CONFIG, and it has no .example." "Pass --robot-config."
    fi
fi
if [ ! -f "$CLIENT_DIR/scripts/eval_gui.py" ]; then
    problem "Missing $CLIENT_DIR/scripts/eval_gui.py" "$IN_CLIENT git pull --ff-only"
elif [ "$MIXED" -eq 1 ] && ! grep -q -- "'--mixed-open'" "$CLIENT_DIR/scripts/eval_gui.py"; then
    problem "This Client's GUI has no --mixed-open option, so it cannot run mixed Open Track" "$IN_CLIENT git pull --ff-only"
fi

# Would the Client and the Policy Server accept their configs? Fail now, not after the models are up.
# Only the error message is shown: the robot config holds tokens, which a YAML excerpt could show.
SHOW_ERROR='
def check(load):
    try:
        load()
    except Exception as e:
        mark = getattr(e, "problem_mark", None)
        text = f"{e.problem} (line {mark.line + 1})" if mark else e
        sys.exit(f"{type(e).__name__}: {text}")
'
SERVER_PORT=""
UNCHECKED=()
ASK_KEY_SERVER=0
if [ -f "$POLICY_DIR/$SERVER_CONFIG" ]; then
    SERVER_PORT=$(awk '$1 == "port:" { print $2; exit }' "$POLICY_DIR/$SERVER_CONFIG")
    SERVER_PORT=${SERVER_PORT:-8000}
    # The key server refuses the examples' placeholder IDs, and then no LLM can run.
    device=$(key_device "$POLICY_DIR/$SERVER_CONFIG")
    if [ -n "$device" ]; then
        ASK_KEY_SERVER=1
        for example in "$POLICY_DIR"/configs/*.example; do
            if [ -f "$example" ] && [ "$(key_device "$example")" = "$device" ]; then
                ASK_KEY_SERVER=0
                problem "key_server.device_id is still the example's placeholder: $device" \
                    "In $POLICY_DIR/$SERVER_CONFIG set key_server.device_id to this station's registered ID," \
                    "or remove the key_server section if this station does not use the key server"
                break
            fi
        done
    fi
fi
if [ "$POLICY_OK" -eq 0 ] || [ -z "$SERVER_PORT" ]; then
    UNCHECKED+=("$SERVER_CONFIG")
elif ! err=$(cd "$POLICY_DIR" && "$POLICY_PY" -c "import sys$SHOW_ERROR"'
from colosseum_policy_server.local_runtime import RuntimeConfig
check(lambda: RuntimeConfig.from_yaml(sys.argv[1]))
' "$SERVER_CONFIG" 2>&1 >/dev/null); then
    problem "The Policy Server rejects its config: $err" "Edit $POLICY_DIR/$SERVER_CONFIG"
elif [ "$ASK_KEY_SERVER" -eq 1 ]; then
    # Only warnings: the VLAs run without the key server. This asks for the status; no key is fetched.
    (cd "$POLICY_DIR" && "$POLICY_PY" -m colosseum_policy_server.key_status --config "$SERVER_CONFIG" 2>/dev/null || true) \
        | "$POLICY_PY" -c '
import json, sys
try:
    reply = json.loads(sys.stdin.read().strip().splitlines()[-1])
    if reply.get("error"):
        print("WARNING:", reply["error"], "- LLMs may not run.")
    else:
        off = {}
        for name, m in {**reply["models"], **reply.get("vla_models", {})}.items():
            if m["status"] != "enabled":
                off.setdefault((m["provider"] or "unknown provider", m["status"]), []).append(name)
        for (provider, status), names in off.items():
            why = "is paused" if status == "paused" else "has no key"
            print(f"WARNING: {provider} {why} on the key server:", ", ".join(names))
except (IndexError, KeyError, TypeError, ValueError, AttributeError):
    print("WARNING: could not ask the key server which LLM keys are enabled; the Policy Server may need an update.")
' || true
fi
if [ "$CLIENT_OK" -eq 0 ] || [ ! -f "$CLIENT_DIR/$ROBOT_CONFIG" ]; then
    UNCHECKED+=("$ROBOT_CONFIG")
elif ! err=$(cd "$CLIENT_DIR" && "$CLIENT_PY" -c "import sys$SHOW_ERROR"'
from colosseum_client.robot_config import RobotClientConfig
def load():
    config = RobotClientConfig.from_yaml(sys.argv[1])
    if sys.argv[2] == "1":
        from colosseum_client.evaluation import validate_mixed_config
        validate_mixed_config(config)
check(load)
' "$ROBOT_CONFIG" "$MIXED" 2>&1 >/dev/null); then
    problem "The Client rejects its robot config: $err" "Edit $CLIENT_DIR/$ROBOT_CONFIG"
fi
if [ -n "$SERVER_PORT" ] && [ -f "$CLIENT_DIR/$ROBOT_CONFIG" ] \
    && ! grep -Eq "^policy_server_url:[[:space:]]*[\"']?ws://127\.0\.0\.1:$SERVER_PORT" "$CLIENT_DIR/$ROBOT_CONFIG"; then
    problem "The robot config does not point at this Policy Server (port $SERVER_PORT)" \
        "In $CLIENT_DIR/$ROBOT_CONFIG set policy_server_url: ws://127.0.0.1:$SERVER_PORT"
fi

# The -capx LLMs (SO-101 only) read capx.sam3_url from the Policy Server config and fail a session
# if it is closed.
if [ "$USE_SAM3" -eq 1 ] && [ "$EMBODIMENT" = so101 ] && [ -n "$SERVER_PORT" ]; then
    cfg_sam3=$(awk '$1 == "sam3_url:" { print $2; exit }' "$POLICY_DIR/$SERVER_CONFIG" | tr -d "\"'")
    if [ -z "$cfg_sam3" ]; then
        echo "NOTE: $SERVER_CONFIG has no capx.sam3_url; -capx models need capx.sam3_url: $SAM3_URL"
    elif [ "${cfg_sam3%/}" != "$SAM3_URL" ]; then
        echo "WARNING: $SERVER_CONFIG has capx.sam3_url: $cfg_sam3, but the NSCC SAM3 server is $SAM3_URL"
    fi
fi

# Ports and the NSCC job
busy=""
if [ "$EMBODIMENT" != bi_so101 ]; then
    for i in 0 1 2 3 4; do
        if port_open $((LOCAL_BASE + i)); then busy+=" $((LOCAL_BASE + i))"; fi
    done
fi
for r in "${EXTRA_RELAYS[@]}"; do
    if port_open "${r%%:*}"; then busy+=" ${r%%:*}"; fi
done
[ -z "$busy" ] || not_ready "Relay ports in use:$busy (old relays still running?)" "pkill -f policy_server_relay.py"
if [ -n "$SERVER_PORT" ] && port_open "$SERVER_PORT"; then
    not_ready "Port $SERVER_PORT is in use (Policy Server already running?). Find and stop what uses it" \
        "lsof -nP -iTCP:$SERVER_PORT -sTCP:LISTEN"
fi
if [ "$EMBODIMENT" != bi_so101 ] && command -v tailscale >/dev/null; then
    ts_line=$(tailscale status 2>/dev/null | awk -v h="$TS_HOST" '$2 == h' || true)
    case "$ts_line" in
        "") not_ready "$TS_HOST is not on your tailnet" \
                "Start the $EMBODIMENT job with TUNNEL=tailscale and MODELS=$JOB_MODELS, then check: tailscale status" ;;
        *offline*) not_ready "$TS_HOST is offline in 'tailscale status'" "Check that the job is still running: qstat -u \$USER (on NSCC)" ;;
    esac
fi

if [ "$PROBLEMS" -gt 0 ]; then
    {
        echo "ERROR: this station is not ready to evaluate ($EMBODIMENT). Problems found: $PROBLEMS. Nothing was started."
        printf '%s' "$REPORT"
        echo
        [ ${#UNCHECKED[@]} -eq 0 ] || echo "Not validated yet, because of the problems above: ${UNCHECKED[*]}"
        echo "Fix these in order, then check again with --check."
    } >&2
    exit 1
fi
echo "Install check passed ($EMBODIMENT)."
[ "$CHECK" -eq 0 ] || exit 0

# ---------- cleanup on exit ----------
RELAY_PIDS=()
SERVER_PID=""
cleanup() {
    trap - EXIT INT TERM
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Stopping the Policy Server..."
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 20); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
        kill -KILL "$SERVER_PID" 2>/dev/null || true
    fi
    if [ ${#RELAY_PIDS[@]} -gt 0 ]; then
        echo "Stopping the relays..."
        kill "${RELAY_PIDS[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
mkdir -p "$LOG_DIR"

# ---------- 1. relays ----------
if [ "$EMBODIMENT" != bi_so101 ]; then
echo "[1/3] Relays: $TS_HOST:$REMOTE_BASE-$((REMOTE_BASE + 4)) -> 127.0.0.1:$LOCAL_BASE-$((LOCAL_BASE + 4))"
for i in 0 1 2 3 4; do
    python3 "$RELAY" --remote "http://$TS_HOST:$((REMOTE_BASE + i))" \
        --port $((LOCAL_BASE + i)) > "$LOG_DIR/relay-$((LOCAL_BASE + i)).log" 2>&1 &
    RELAY_PIDS+=($!)
done
for r in "${EXTRA_RELAYS[@]}"; do
    IFS=: read -r lport rport label timeout <<< "$r"
    echo "      $label: $TS_HOST:$rport -> 127.0.0.1:$lport (timeout ${timeout}s)"
    python3 "$RELAY" --remote "http://$TS_HOST:$rport" --port "$lport" --timeout "$timeout" \
        > "$LOG_DIR/relay-$lport.log" 2>&1 &
    RELAY_PIDS+=($!)
done

echo "      Waiting up to ${WAIT}s for the models (Ctrl-C to abort)..."
deadline=$((SECONDS + WAIT))
next_report=$((SECONDS + 15))
SAM3_READY=0
while :; do
    READY=()
    for i in 0 1 2 3 4; do
        if healthy $((LOCAL_BASE + i)); then READY[i]=1; else READY[i]=0; fi
    done
    n_ready=$((READY[0] + READY[1] + READY[2] + READY[3] + READY[4]))
    if [ "$USE_SAM3" -eq 1 ] && [ "$SAM3_READY" -eq 0 ] && sam3_up; then SAM3_READY=1; fi
    [ "$n_ready" -eq 5 ] && { [ "$USE_SAM3" -eq 0 ] || [ "$SAM3_READY" -eq 1 ]; } && break
    for pid in "${RELAY_PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null || die "a relay exited; see $LOG_DIR/relay-*.log"
    done
    [ "$SECONDS" -ge "$deadline" ] && break
    if [ "$SECONDS" -ge "$next_report" ]; then
        if [ "$USE_SAM3" -eq 1 ]; then
            echo "      $n_ready/5 ready, SAM3 $([ "$SAM3_READY" -eq 1 ] && echo ready || echo 'not yet')..."
        else
            echo "      $n_ready/5 ready..."
        fi
        next_report=$((SECONDS + 15))
    fi
    sleep 3
done
for i in 0 1 2 3 4; do
    status="ready"; [ "${READY[i]}" -eq 1 ] || status="NOT READY"
    printf '      %-11s http://127.0.0.1:%s  %s\n' "${MODELS[i]}" $((LOCAL_BASE + i)) "$status"
done
for r in "${EXTRA_RELAYS[@]}"; do
    IFS=: read -r lport rport label timeout <<< "$r"
    status="ready"; healthy "$lport" || status="NOT READY (is the service up on $TS_HOST:$rport?)"
    printf '      %-11s http://127.0.0.1:%s  %s\n' "$label" "$lport" "$status"
done
if [ "$USE_SAM3" -eq 1 ]; then
    status="ready"; [ "$SAM3_READY" -eq 1 ] || status="NOT READY"
    printf '      %-11s %s  %s (no relay)\n' SAM3 "$SAM3_URL" "$status"
fi
[ "$n_ready" -gt 0 ] || die "no model answered through $TS_HOST. Check the job (qstat -u \$USER) and" \
    "that it runs with TUNNEL=tailscale and MODELS=$JOB_MODELS."
[ "$n_ready" -eq 5 ] || echo "WARNING: continuing without the models marked NOT READY."
if [ "$USE_SAM3" -eq 1 ] && [ "$SAM3_READY" -eq 0 ]; then
    impact=""; [ "$EMBODIMENT" = so101 ] && impact=" the -capx models will fail."
    echo "WARNING: SAM3 is not answering at $SAM3_URL;$impact Check" \
        "$EMBODIMENT/sam3/stderr.<jobid>.log on NSCC, or pass --no-sam3 if the job runs without it."
fi
fi

# ---------- 2. Policy Server ----------
echo "[2/3] Policy Server: $POLICY_DIR/$SERVER_CONFIG"
( cd "$POLICY_DIR" && exec "$POLICY_BIN" --config "$SERVER_CONFIG" ) > "$LOG_DIR/policy-server.log" 2>&1 &
SERVER_PID=$!
deadline=$((SECONDS + 120))
until port_open "$SERVER_PORT"; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        tail -n 20 "$LOG_DIR/policy-server.log" >&2
        die "the Policy Server exited; see $LOG_DIR/policy-server.log"
    fi
    [ "$SECONDS" -lt "$deadline" ] || die "the Policy Server did not start in 120 s; see $LOG_DIR/policy-server.log"
    sleep 1
done
echo "      Running on ws://127.0.0.1:$SERVER_PORT (log: $LOG_DIR/policy-server.log)"

# ---------- 3. web GUI ----------
GUI_ARGS=(--config "$ROBOT_CONFIG" --server-dir "$POLICY_DIR" --server-config "$SERVER_CONFIG")
if [ -n "$KEEP_DAYS" ]; then GUI_ARGS+=(--keep-days "$KEEP_DAYS"); fi
mode="this station's policies only"
if [ "$OFFLINE" -eq 1 ]; then GUI_ARGS+=(--offline); mode="offline"; fi
if [ "$MIXED" -eq 1 ]; then GUI_ARGS+=(--mixed-open); mode="mixed Open Track (remote inference allowed)"; fi
echo "[3/3] Web GUI, $mode: open http://127.0.0.1:8770 (Ctrl-C here stops everything; logs in $LOG_DIR)"
status=0
( cd "$CLIENT_DIR" && exec "$CLIENT_PY" scripts/eval_gui.py "${GUI_ARGS[@]}" ) || status=$?
exit "$status"
