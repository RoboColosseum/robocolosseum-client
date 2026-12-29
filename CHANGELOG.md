# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

- `adapter_config.model_overrides`: adapter settings, such as step limits, for one model's trials only.
- YAM: `adapter_config.camera_fps` (30 or 15). 15 lets three cameras share one USB 2 bus, for testing.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
