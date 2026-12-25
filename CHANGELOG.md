# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

### Added
- Run robot agent harness models (`<llm>-show-harness`, `-uni-agent`, `-amp1-basic`, `-orah`) when the Router assigns them: the Client sends the provider API key, waits up to 10 minutes per plan and expects joint control.
- Harness Eval Station (`scripts/eval_gui.py --harness`): offline A/B evaluation of harness policies only, pairing the least-tested harnesses first. `--offline-llms` lets offline mode pick LLM policies too.

### Impact on stations
- None unless the station serves harness models. Those need an Anthropic API key (a Claude Code login cannot run a harness) and `deadline_ms: 600000`.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
