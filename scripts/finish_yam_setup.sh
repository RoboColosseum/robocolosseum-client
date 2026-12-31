#!/usr/bin/env bash
# Kept for its old name: the YAM system setup is now part of setup_station.sh, which run_nscc_eval.sh runs first.
exec bash "$(dirname "${BASH_SOURCE[0]}")/setup_station.sh" -e yam ${CLIENT_DIR:+--client-dir "$CLIENT_DIR"} "$@"
