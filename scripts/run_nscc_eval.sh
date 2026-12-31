#!/usr/bin/env bash
# Run an evaluation on this laptop with the VLAs served from NSCC: the five relays, the local Policy
# Server, then the web GUI (http://127.0.0.1:8770). Ctrl-C stops everything. A setup that is already
# running, or was left behind, is stopped first. Start the robot's NSCC
# job first (TUNNEL=tailscale). It uses the Client checkout it is in and the robocolosseum-policy-server
# folder next to that checkout; both need their .venv synced.
# On YAM it also relays 127.0.0.1:9160 and 9161 to the Praxis and Optimist services on the GPU host
# ($TS_HOST, same ports), which run outside the NSCC job: their status is reported, but the script
# does not wait for them.
#
#   bash scripts/run_nscc_eval.sh                  # this station's policies only
#   bash scripts/run_nscc_eval.sh --mixed-open     # also allow remote inference (mixed Open Track)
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
#   --force                      also replace a setup that is recording an evaluation: its run ends and
#                                the arms return to their start pose first (without it: refused)
#   -e, --embodiment so101|yam|bi_so101   robot on this laptop (default: the only configs/robot.<embodiment>.yaml)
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
# This user's processes whose program or script is one of $1 (a regex), one pid a line. Never this
# script itself, what started it, or its own children.
running() {
    ps -axo pid=,ppid=,uid=,args= | awk -v me=$$ -v uid="$(id -u)" -v names="$1" '
        { pid = $1; parent[pid] = $2; owner = $3
          $1 = $2 = $3 = ""; sub(/^ +/, "")
          if (owner == uid && $0 ~ ("^([^ ]*/)?([Pp]ython[0-9.]*|bash|sh)( -[^ ]+)* ([^ ]*/)?(" names ")( |$)")) found[pid] = 1 }
        END {
            for (p = me; p > 1; p = parent[p]) skip[p] = 1
            for (pid in found) {
                for (p = pid; p > 1 && p != me; p = parent[p]);
                if (p != me && !(pid in skip)) print pid
            }
        }'
}
# Ask the processes named $1 to stop and wait up to $2 seconds. Fails if some are still there.
stop_and_wait() {
    local pids until=$((SECONDS + $2))
    pids=$(running "$1")
    [ -n "$pids" ] || return 0
    kill -TERM $pids 2>/dev/null || true
    while [ -n "$(running "$1")" ]; do
        [ "$SECONDS" -lt "$until" ] || return 1
        sleep 1
    done
}
stop_running_setup() {
    local gui='eval_gui[.]py' launcher='run_nscc_eval[.]sh'
    local rest='colosseum-policy-local|policy_server_relay[.]py' pids
    [ -n "$(running "$gui|$launcher|$rest")" ] || return 0
    # The GUI answers 409 here during an evaluation. Otherwise this only clears its last message.
    if [ "$FORCE" -eq 0 ] && [ -n "$(running "$gui")" ] && [ "$(curl -s -m 5 -o /dev/null \
            -w '%{http_code}' -X POST http://127.0.0.1:8770/api/eval/reset || true)" = 409 ]; then
        die "an evaluation is being recorded in the setup that is already running. Finish it at" \
            "http://127.0.0.1:8770, or pass --force to end it now."
    fi
    echo "Stopping the setup that is already running..."
    # The GUI first, and never with KILL: it ends a run and brings the arms back before it exits.
    stop_and_wait "$gui" 180 || die "the running eval GUI (pid $(running "$gui" | xargs)) did not stop in 180 s." \
        "It may still be moving the arms; check the robot before you kill it."
    # Its launcher then stops its own Policy Server and relays. What is left had lost its launcher.
    stop_and_wait "$launcher" 40 || die "the running $0 (pid $(running "$launcher" | xargs)) did not stop"
    if ! stop_and_wait "$rest" 20; then
        pids=$(running "$rest")
        [ -z "$pids" ] || kill -KILL $pids 2>/dev/null || true
        sleep 1
    fi
    echo "      Stopped."
}
sam3_up() { curl -sf -m 5 -o /dev/null "$SAM3_URL/openapi.json"; }   # SAM3 has no /healthz

EMBODIMENT=""
MIXED=0
OFFLINE=0
FORCE=0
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
        --mixed-open|--mix-open) MIXED=1; shift ;;
        --offline) OFFLINE=1; shift ;;
        --force) FORCE=1; shift ;;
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
POLICY_DIR=$(cd "$POLICY_DIR" 2>/dev/null && pwd) || die "no $POLICY_DIR; pass --policy-dir"
CLIENT_DIR=$(cd "$CLIENT_DIR" 2>/dev/null && pwd) || die "no $CLIENT_DIR; pass --client-dir"
RELAY=$POLICY_DIR/scripts/policy_server_relay.py
POLICY_BIN=$POLICY_DIR/.venv/bin/colosseum-policy-local
CLIENT_PY=$CLIENT_DIR/.venv/bin/python
LOG_DIR=$CLIENT_DIR/local/logs/nscc-$EMBODIMENT
[ -f "$RELAY" ] || die "missing $RELAY; update robocolosseum-policy-server (git pull --ff-only)"
[ -x "$POLICY_BIN" ] || die "missing $POLICY_BIN; in $POLICY_DIR run: uv sync --locked --inexact --extra agent --extra dreamlabs"
[ -x "$CLIENT_PY" ] || die "missing $CLIENT_PY; in $CLIENT_DIR run: uv sync --extra yam --extra gui (see README)"
[ -f "$POLICY_DIR/$SERVER_CONFIG" ] || die "missing $POLICY_DIR/$SERVER_CONFIG"
[ -f "$CLIENT_DIR/$ROBOT_CONFIG" ] || die "missing $CLIENT_DIR/$ROBOT_CONFIG"
[ -f "$CLIENT_DIR/scripts/eval_gui.py" ] || die "missing $CLIENT_DIR/scripts/eval_gui.py"
if [ "$MIXED" -eq 1 ]; then
    grep -q -- "'--mixed-open'" "$CLIENT_DIR/scripts/eval_gui.py" \
        || die "$CLIENT_DIR/scripts/eval_gui.py has no --mixed-open option; this client's GUI cannot run mixed Open Track"
fi
command -v python3 >/dev/null || die "python3 not found (the relays need it)"
command -v curl >/dev/null || die "curl not found"

SERVER_PORT=$(awk '$1 == "port:" { print $2; exit }' "$POLICY_DIR/$SERVER_CONFIG")
SERVER_PORT=${SERVER_PORT:-8000}
grep -Eq "^policy_server_url:[[:space:]]*[\"']?ws://127\.0\.0\.1:$SERVER_PORT" "$CLIENT_DIR/$ROBOT_CONFIG" \
    || die "$CLIENT_DIR/$ROBOT_CONFIG: policy_server_url must be ws://127.0.0.1:$SERVER_PORT"

# Fail now, not after the models are up, if the Client or Policy Server rejects its config.
( cd "$CLIENT_DIR" && "$CLIENT_PY" -c '
import sys
from colosseum_client.robot_config import RobotClientConfig
config = RobotClientConfig.from_yaml(sys.argv[1])
if sys.argv[2] == "mixed":
    from colosseum_client.evaluation import validate_mixed_config
    validate_mixed_config(config)
' "$ROBOT_CONFIG" "$([ "$MIXED" -eq 1 ] && echo mixed || echo local)" ) \
    || die "$CLIENT_DIR/$ROBOT_CONFIG is not valid for this Client (see the error above)"
( cd "$POLICY_DIR" && .venv/bin/python -c '
import sys
from colosseum_policy_server.local_runtime import RuntimeConfig
RuntimeConfig.from_yaml(sys.argv[1])
' "$SERVER_CONFIG" ) || die "$POLICY_DIR/$SERVER_CONFIG is not valid for this Policy Server (see the error above)"

# The -capx LLMs (SO-101 only) read capx.sam3_url from the Policy Server config and fail a session
# if it is closed.
if [ "$USE_SAM3" -eq 1 ] && [ "$EMBODIMENT" = so101 ]; then
    cfg_sam3=$(awk '$1 == "sam3_url:" { print $2; exit }' "$POLICY_DIR/$SERVER_CONFIG" | tr -d "\"'")
    if [ -z "$cfg_sam3" ]; then
        echo "NOTE: $SERVER_CONFIG has no capx.sam3_url; -capx models need capx.sam3_url: $SAM3_URL"
    elif [ "${cfg_sam3%/}" != "$SAM3_URL" ]; then
        echo "WARNING: $SERVER_CONFIG has capx.sam3_url: $cfg_sam3, but the NSCC SAM3 server is $SAM3_URL"
    fi
fi

if [ "$EMBODIMENT" != bi_so101 ] && command -v tailscale >/dev/null; then
    ts_line=$(tailscale status 2>/dev/null | awk -v h="$TS_HOST" '$2 == h' || true)
    [ -n "$ts_line" ] || die "$TS_HOST is not on your tailnet. Start the $EMBODIMENT job with TUNNEL=tailscale" \
        "and MODELS=$JOB_MODELS, then check 'tailscale status'."
    case "$ts_line" in *offline*) die "$TS_HOST is offline in 'tailscale status'; is the job still running?" ;; esac
fi

# ---------- stop a setup that is already running ----------
# Last of the checks, so that a wrong option or config does not take down a working setup.
stop_running_setup

for i in 0 1 2 3 4; do
    port_open $((LOCAL_BASE + i)) \
        && die "port $((LOCAL_BASE + i)) is in use by another program"
done
for r in "${EXTRA_RELAYS[@]}"; do
    port_open "${r%%:*}" \
        && die "port ${r%%:*} is in use by another program"
done
port_open "$SERVER_PORT" && die "port $SERVER_PORT is in use by another program"

# ---------- cleanup on exit ----------
RELAY_PIDS=()
SERVER_PID=""
cleanup() {
    trap - EXIT
    trap '' INT TERM HUP   # finish stopping, also when the terminal was closed
    set +e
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
trap 'exit 130' INT TERM HUP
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
