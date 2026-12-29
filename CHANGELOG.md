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

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
