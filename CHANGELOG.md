# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

- Policy failures print as `Inference failed: <code>: <message>`. The Client waits up to 1 s past `deadline_ms` for the policy server's reason before it reports a bare timeout.
- Eval GUI: when the Policy Server config has a `key_server` section, the Keys check asks the key server instead of
  needing each provider's key on this station. The Router is only offered providers whose key is enabled there, checked
  again at the start of each evaluation.
- Eval GUI: Dream-1's key can come from the key server. Where the key server has no key, or cannot be reached, a working
  key on this station is used. A paused key is not replaced. Needs the matching Policy Server.
- `scripts/finish_yam_setup.sh`: one-time system setup for a YAM station that uses a uv `.venv` (CAN and RealSense udev rules, I2RT SDK).
- `scripts/run_nscc_eval.sh`: starts the relays to the VLAs hosted on NSCC, the local Policy Server and the eval GUI.
- On a station with config sync, the config files cannot change while an evaluation runs, however it was started: `run_nscc_eval.sh`,
  the eval GUI, `record_evals.py`, `colosseum-robot`, `colosseum-rover-ui` and `local_check` hold colosseum-sync's lock, and an
  update that a power cut left half done is undone before they read a config. They do not start when
  config sync is installed but its command is missing. Nothing changes on other computers.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
