# Versioning and Release Policy — robocolosseum-client

This repository is the station software: it drives the robots, talks to the Router, records trials and uploads datasets. Stations must always run a **tagged release**, so every evaluation can be traced to the exact code that produced it.

## 1. Version numbers

We use [Semantic Versioning](https://semver.org/): `vMAJOR.MINOR.PATCH`.

| Part | Bump when | Examples |
|---|---|---|
| **MAJOR** | A change is **incompatible** with the other side of the protocol, with recorded datasets, or with existing configs. | A new field becomes mandatory (e.g. `raw_actions`); an action/observation shape changes; a dataset format version changes; a config key is removed or renamed. |
| **MINOR** | A backwards-compatible feature. | A new model adapter or backend; a new optional protocol field; a new robot; a new optional config key. |
| **PATCH** | A backwards-compatible bug fix, docs, tests, or CI. | A crash fix; a corrected default that does not change recorded data. |

Rules:

- The version in `pyproject.toml` **must equal** the latest tag (without the `v`). A release PR bumps it.
- Tags are immutable. A broken release is fixed by a new PATCH release, never by moving or deleting a tag.
- `v1.0.1` (2026-12-17) is the first versioned baseline. Earlier commits are unversioned.

## 2. Compatibility between `robocolosseum-client` and `robocolosseum-policy-server`

The two repositories share one protocol (`proto/colosseum.proto`) and one dataset contract. Therefore:

- **`MAJOR.MINOR` of the two repositories move together.** Client `v1.4.x` is supported with policy-server `v1.4.x`. PATCH numbers are independent.
- **`proto/colosseum.proto` is maintained in `robocolosseum-policy-server`.** The copy in `robocolosseum-client` must define exactly the same messages and fields as the policy-server release it pairs with (comments may differ); CI should check this.
- A change that touches the protocol or the dataset contract **must be opened as paired PRs** in both repositories. The pair is merged together and released together. Merging only one side is not allowed (this is how client #2 and policy-server #2 drifted apart for three weeks).
- `RelayFrame.protocol_version` is increased whenever the wire format changes incompatibly (a MAJOR release).

The table below is updated with every MINOR or MAJOR release:

| client | policy-server | Router | Notes |
|---|---|---|---|
| 1.0.x | 1.0.x | production (onrender) as of 2026-12-17 | Baseline. `raw_actions` evidence (r16 dataset) on both sides. |

## 3. What a pull request must declare

Every PR description answers these four questions (see the PR template):

1. Does it change the protocol, the action/observation contract, or the dataset format? If yes, link the paired PR in the other repository and mark it **MAJOR** or **MINOR**.
2. Does it change robot-safety behaviour (joint limits, step limits, jump checks, gripper limits)? If yes, attach a real-station run (evaluation id) before merge.
3. Does it add or change a dependency? Dependencies must come from PyPI or from an organisation-owned repository at a pinned commit. Personal forks are not accepted.
4. Does it change the minimum Python version or another runtime requirement? If yes, it is at least MINOR and must be called out in the changelog.

## 4. Review and merge

- Changes reach `main` only through pull requests.
- Each PR needs approval from a **code owner who is not the author**. Current code owners: **Ethan** (`@frodobots`) and **Tan Sang** (`@sangnt1552314`).
- CI must pass.
- Contributors outside the core team (partner labs, model owners) open PRs from forks.

## 5. Releasing

Only code owners release. Steps:

1. Open a release PR that:
   - bumps `version` in `pyproject.toml` (and the project entry in `uv.lock`);
   - adds a section to `CHANGELOG.md` with two sub-headings: **Impact on stations** and **Impact on model owners**.
2. After the release PR is merged, tag the merge commit:
   ```bash
   git tag -a vX.Y.Z -m "vX.Y.Z"
   git push origin vX.Y.Z
   ```
3. Create a GitHub Release from the tag with the changelog section as the notes.
4. For a MINOR or MAJOR release, release the paired version of the other repository at the same time and update the compatibility table above.

## 6. Deploying to stations

- A station runs a **git checkout of a release tag**, e.g. `git checkout v1.0.1`. Copying the source tree and editing it in place is not allowed.
- Station-specific values (camera serials, joint limits, thresholds, Router URL, tokens) belong in the station config file, not in code. A behaviour change that needs a code edit is a PR and a release.
- Roll out a new release to **one station first**, run one evaluation end to end (recording, export, dataset upload), then roll it out to the other stations. Roll back by checking out the previous tag.
- Each station records the release it runs. Evaluation datasets should carry the client version in their metadata.
