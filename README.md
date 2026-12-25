# RoboColosseum Client

Run robot evaluations for the [RoboColosseum](https://robocolosseum.ai/)
Open Track. The Client controls the robot, communicates with the Policy Server,
and records and uploads evaluation results.

## 1. Install

Requirements: **Python 3.10 or newer**, **uv**, and **FFmpeg** for recording export.

```bash
git clone https://github.com/RoboColosseum/robocolosseum-client.git
cd robocolosseum-client
```

## 2. Getting Started

```bash
cp configs/robot.yaml.example configs/robot.yaml
```

Edit `configs/robot.yaml` for your setup. See the
[Configuration example](configs/robot.yaml.example) for configuration details.

Install first, then run:

```bash
uv sync --extra <robot_type>
.venv/bin/colosseum-robot configs/robot.yaml
```

Or install and run in one command:

```bash
uv run --extra <robot_type> colosseum-robot configs/robot.yaml
```

Follow the prompts to enter an instruction or select a task, start the trial,
and submit the evaluation. Recordings are saved under `eval_runs/` by default.
After a successful LeRobot export, the trial's source PNGs are deleted, even
when upload is skipped. Videos, Parquet, metadata and `frames.jsonl` remain for
upload retries. Failed exports retain PNGs. The final observation without an
action retains its numeric record only; its image is not included in the dataset.

### Open Track with local and remote policies

If your router supports mixed assignments, start the station's usual local
Policy Server and keep its `policy_server_url` and provider settings in the
Client YAML. Use JPEG or raw images. Run the updated Client with

```bash
.venv/bin/colosseum-robot configs/robot.yaml --mixed-open
```

The router chooses two eligible policies for the same robot. Either side
can run locally or through a connected remote worker. This flag does not
force any particular opponent. Remote workers must be idle at selection and
available at their turn. If a worker goes offline before matching, keep the
evaluation folder and use `--resume EVALUATION_ID` with the same config
when it returns. Resolve an unfinished assignment before starting another.

Without the flag, a configured `policy_server_url` still selects local
inference and an empty one selects remote inference.

## Supported robots

| Robot | `robot_type` | Status |
| --- | --- | --- |
| [Franka](src/colosseum_client/robots/franka.py) | `franka` | Implemented |
| [SO-ARM101](src/colosseum_client/robots/so101.py) | `so101` | [LeRobot driver and setup](docs/so101.md) |
| [Bimanual SO-ARM101](src/colosseum_client/robots/bi_so101.py) | `bi_so101` | [LeRobot driver and setup](docs/bi_so101.md); hardware validation pending |
| [Bimanual YAM](src/colosseum_client/robots/yam.py) | `yam` | [I2RT driver and setup](docs/yam.md); hardware validation pending |
| [Unitree G1](src/colosseum_client/robots/g1.py) | `g1` | TODO |
| [Earth Rover Mini+](src/colosseum_client/robots/earth_rover_mini_plus.py) | `earth_rover_mini_plus` | [FrodoBots platform link and setup](docs/earth-rover-mini-plus.md); physical validation pending |

[Adding a new robot](docs/robot-adapters.md)

[YAM local evaluations with VLAs and LLMs: record, review and submit](docs/local-evals.md)

### YAM Eval Station (GUI)

Once the [one-time YAM setup](docs/local-evals.md#one-time-setup) is done,
including gripper calibration with `scripts/calibrate_yam_gripper.py`, one
browser page replaces the separate terminals for the Policy Server, recording
and review:

```bash
uv pip install --python .venv/bin/python -e '.[gui]'   # once
.venv/bin/python scripts/eval_gui.py
# open http://127.0.0.1:8770
```

- **Setup** checks the GPU, CAN, both arms, the 3 cameras, the Router, the API
  keys and the Policy Server, and shows a green tick for each one that passes.
  It starts the Policy Server for you, and Ctrl-C stops it and frees the GPU.
- **Record** takes the task, then runs A and B with live camera frames, a step
  counter and a STOP button (or Esc).
- **Review** collects scores, a preference and your observations, which
  Claude Haiku turns into written feedback, then submits to the Router or
  discards the evaluation.

It defaults to joint control (`configs/robot.yam-joint-llm.yaml`). For EE
control, pass `--config` and `--server-config`; see
[EE control](docs/local-evals.md#ee-control-instead-of-joint-control).
CaP-X models (`<llm>-capx`) need the Policy Server's `capx` extra, a one-time
SAM3 install, `deadline_ms: 180000` in the Client config, and a head camera
that does not share a USB 2.0 bus with a wrist camera; see
[CaP-X models](docs/local-evals.md#cap-x-models).
A software STOP is not an emergency stop, so keep the physical stop within reach.

**Harness Eval Station.** `scripts/eval_gui.py --harness` is the same window for
the robot agent harnesses only (Show-Harness, uni-robot-agent, AMP1 basic and,
on SO-101, ORAH). It runs offline and pairs the two least-tested harnesses for each
evaluation, never a VLA or another LLM policy. See
[harness-bench harnesses](docs/local-evals.md#harness-bench-harnesses).

## Reference

[Evaluation flow & API reference](docs/client-reference.md)

### LLM relay credentials

The Router supplies each LLM's API URL; no Client base-URL setting is needed.
`llm_api_keys.openai`, `.xai`, `.anthropic`, and `.google` select credentials by the
assigned model name (`gpt-*`, `grok-*`, `claude-*`, `gemini-*`), including when they
all use one relay host. Use that relay's respective keys, not unrelated
official-provider keys. The Router sends Gemini as `gemini-4-hydrogen` (policyId
`gemini-4-hydrogen-yam`), and a `google` key offers it to the Router; see
[Gemini](docs/local-evals.md#gemini-gemini-4-hydrogen). The Policy Server calls
Gemini through the Antigravity CLI with that key, so install `agy` on the Policy
Server machine: `curl -fsSL https://antigravity.google/cli/install.sh | bash`.
For example:

```yaml
llm_api_keys:
  openai: env:YHLXJ_OPENAI_KEY
  xai: env:YHLXJ_XAI_KEY
  anthropic: env:YHLXJ_ANTHROPIC_KEY
deadline_ms: 120000
```

`env:` resolves process environment variables; it does not load `.env` by
itself. Literal key values in a private YAML config are also supported.
The Client sends only capability names/legacy URLs to Router, never keys.
Upgrade Router before this Client: `/next` now includes `llm_providers`.

### Evaluation country

Client tokens carry a default `country` (two-letter code, for example `SG` or `CN`).
The router snapshots it when creating an evaluation. Leave `country` absent or empty
in the robot YAML to inherit it, or set `country: CN` / pass `--country CN` to override
that evaluation. `scene` remains the location/setup. Changing token defaults does not
rewrite saved or resumed evaluations.
