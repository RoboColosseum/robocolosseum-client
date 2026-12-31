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
- `scripts/setup_station.sh`: installs what a new station laptop needs, after asking: system packages, uv, both `.venv`
  folders and, on YAM, the I2RT SDK and the CAN and RealSense udev rules. `scripts/run_nscc_eval.sh` runs it first;
  `--skip-setup` turns that off. `scripts/finish_yam_setup.sh` now only calls it.
- `uv.lock` covers the `gui` and `earth-rover` extras again, so `uv sync --locked` works.
- `scripts/run_nscc_eval.sh`: starts the relays to the VLAs hosted on NSCC, the local Policy Server and the eval GUI.
- `.gitignore` covers dated backups (`*.bak-*`), a linked `.venv` and `.DS_Store`, so a station checkout stays clean.
- `adapter_config.model_overrides`: adapter settings, such as step limits, for one model's trials only.
- YAM: `adapter_config.camera_fps` (30 or 15). 15 lets three cameras share one USB 2 bus, for testing.

### Added
- Eval GUI and `scripts/run_nscc_eval.sh`: at start, local evaluations not touched for 7 days are deleted, except those waiting for review, submission or upload. `--keep-days N` changes the limit; 0 turns it off.
- YAM: optional `adapter_config.start_poses` moves both arms to a fixed pose before a given model takes over.
- Local inference: when the Policy Server asks for `history` (Optimist on YAM), the Client waits until the arms are still before each request, which also carries the last 1.5 s of arm states and camera frames. All frames go as JPEG. It is not recorded. Release together with the matching Policy Server.

### Impact on stations
- **Old local evaluations are now deleted when the Eval GUI starts.** Copy recordings you want to keep out of `evaluation_dir`, or start with `--keep-days 0`.
- `scripts/run_nscc_eval.sh` asks to install missing software before it starts. Started without a terminal, it stops and
  prints the commands instead; pass `--skip-setup` to start anyway.
- Otherwise none, unless `start_poses` is set or the assigned model asks for history.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
