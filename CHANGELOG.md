# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

- Policy failures print as `Inference failed: <code>: <message>`. The Client waits up to 1 s past `deadline_ms` for the policy server's reason before it reports a bare timeout.
- Eval GUI: when the Policy Server config has a `key_server` section, the Keys check asks the key server instead of
  needing each provider's key on this station. The Router is only offered providers whose key is enabled there, checked
  again at the start of each evaluation.
- Eval GUI: Dream-1's key can come from the key server. Where the key server has no key, or cannot be reached, a working
  key on this station is used. A paused key is not replaced. Needs the matching Policy Server.
- Robot config: `offline_policies` lists the Policy Server models, LLMs included, that offline mode picks from. It
  replaces the temporary `OFFLINE_INCLUDE_LLM` variable.
- Eval GUI and `scripts/record_evals.py`: `--mixed-open` allows A or B to run on a connected remote worker. The GUI then
  shows a Mixed pool / Local only switch.
- Eval GUI: the Keys check asks for the OpenRouter key when a configured model needs it, and offline only for the keys
  that the offline policies need.
- `scripts/finish_yam_setup.sh`: one-time system setup for a YAM station that uses a uv `.venv` (CAN and RealSense udev rules, I2RT SDK).
- `scripts/run_nscc_eval.sh`: starts the relays to the VLAs hosted on NSCC, the local Policy Server and the eval GUI.
- `.gitignore` covers dated backups (`*.bak-*`), a linked `.venv` and `.DS_Store`, so a station checkout stays clean.
- `adapter_config.model_overrides`: adapter settings, such as step limits, for one model's trials only.
- YAM: `adapter_config.camera_fps` (30 or 15). 15 lets three cameras share one USB 2 bus, for testing.

### Added
- Eval GUI and `scripts/run_nscc_eval.sh`: at start, local evaluations not touched for 7 days are deleted, except those waiting for review, submission or upload. `--keep-days N` changes the limit; 0 turns it off.
- `scripts/run_nscc_eval.sh` verifies the installation before it starts anything: both `.venv` folders, the packages this
  robot needs (I2RT included) and both configs. It lists every problem at once, each with its fix. `--check` only checks.
  A `key_server.device_id` left at the example's placeholder is a problem; paused or missing keys and an unreachable key
  server are warnings.
- YAM: optional `adapter_config.start_poses` moves both arms to a fixed pose before a given model takes over.
- Local inference: when the Policy Server asks for `history` (Optimist on YAM), the Client waits until the arms are still before each request, which also carries the last 1.5 s of arm states and camera frames. All frames go as JPEG. It is not recorded. Release together with the matching Policy Server.

### Impact on stations
- **Old local evaluations are now deleted when the Eval GUI starts.** Copy recordings you want to keep out of `evaluation_dir`, or start with `--keep-days 0`.
- `scripts/run_nscc_eval.sh` now refuses to start when a needed package is missing from the Client's `.venv`. Run it with `--check` after updating.
- Otherwise none, unless `start_poses` is set or the assigned model asks for history.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
