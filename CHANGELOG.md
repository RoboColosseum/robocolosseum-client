# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

### Added
- YAM: optional `adapter_config.start_poses` moves both arms to a fixed pose before a given model takes over.
- Local inference: when the Policy Server asks for `history` (Optimist on YAM), the Client waits until the arms are still before each request, which also carries the last 1.5 s of arm states and camera frames. All frames go as JPEG. It is not recorded. Release together with the matching Policy Server.

### Impact on stations
- None, unless `start_poses` is set or the assigned model asks for history.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
