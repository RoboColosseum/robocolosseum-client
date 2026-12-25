# YAM evaluations with local VLAs: record A/B, review, then submit

For opt-in continuous data capture and the physical 30 Hz training export, see
[R16 data installation](r16-dataset-install.md) and [low-level changes and validation](r16-dataset-changes.md).

The five VLAs (G05, GR00T, MolmoAct2, LingBot, pi05) run as local checkpoints
on this machine's GPU. The LLM policies (GPT, Grok, Claude Opus, Claude Fable
and Gemini) run through their APIs and the local Policy Server, using Inspect
Robots with `joint_pos` actions; for Gemini see
[Gemini](#gemini-gemini-4-hydrogen). Both LLMs and VLAs use the Router's 14-value `joint_position`
contract: six joints and one gripper for each arm. The Client drives both
policy types through its calibrated YAM joint driver. The Router assigns the
model and run IDs. Scores, videos and datasets are submitted only when you
click **Save + Submit** on the review page.

The former end-effector (EE) setup, where LLMs send EE targets and the Client
solves IK, is still available. See [EE control](#ee-control-instead-of-joint-control).

> [!IMPORTANT]
> Every new instruction starts a **new evaluation**. The Router allows one
> pending evaluation per evaluator, so submit a recording before starting the
> next one if you want it uploaded.

This guide assumes `~/colosseum-client` and
[`~/colosseum-policy-server`](https://github.com/frodobots-org/colosseum-policy-server)
are checked out side by side.

- Client config: `configs/robot.yam-joint-llm.yaml`, used for recording and review.
- Policy Server config: `local/local-runtime-yam-agent-joint.yaml`. It holds the
  5 VLA and 5 LLM entries. Each VLA has a `launcher` that starts its checkpoint
  on a local port (8202–8206). Each LLM has `control_mode: joint_pos`.
- Both configs share the same calibrated 12-joint bounds and `joint_max_step`.
  The Client's joint clipping applies to LLM and VLA actions alike.
- GPT, Grok, Claude and Gemini use your official OpenAI, xAI, Anthropic and
  Google Gemini API keys. Gemini is called through the Antigravity CLI (`agy`),
  which bills your Gemini API key.

Both config files are git-ignored because they contain a Router token and
machine-specific paths. Create them from the tracked templates
`configs/robot.yam-joint-llm.yaml.example` (Client) and
`configs/local-runtime-yam-joint.yaml.example` (Policy Server).

A VLA worker starts **on demand** when the Router assigns it. Only one fits on
a 24 GB GPU at a time. The first step of a VLA run waits while the checkpoint
loads, for up to 10 minutes (`start_timeout_seconds: 600`). Worker logs go to
the Policy Server's `local-policy-logs/`.

> [!WARNING]
> Before a physical LLM trial, verify that the LLM `name`, `url` and
> `revision` values in the Policy Server config exactly match the current Router
> registrations. Also check the joint limits and gripper calibration against the
> rig. Keep the robot attended, with the emergency stop within reach.

## One-time setup

### Client

1. Install the Client, YAM extra and I2RT as in [YAM setup](yam.md#install-and-configure-the-robot-host).
2. Create the config, then fill in the Router URL, token, institution, camera
   serials, CAN channels, gripper calibration (`scripts/calibrate_yam_gripper.py`),
   joint limits and `joint_max_step`:
   ```bash
   cd ~/colosseum-client
   cp configs/robot.yam-joint-llm.yaml.example configs/robot.yam-joint-llm.yaml
   ```
   Recordings go to the git-ignored `local/eval_runs` folder.
3. Put the LLM API keys in a private file:
   ```bash
   mkdir -p local && install -m 600 /dev/null local/llm-keys.env
   ```
   ```bash
   export OPENAI_API_KEY=...
   export XAI_API_KEY=...
   export ANTHROPIC_API_KEY=...
   export GEMINI_API_KEY=...
   ```
4. Install `ffmpeg`, which the review page uses to encode preview videos.

### Policy Server

1. Install the Inspect agent:
   ```bash
   cd ~/colosseum-policy-server
   uv sync --extra agent
   ```
   To also run CaP-X models, use `uv sync --extra capx` instead; see
   [CaP-X models](#cap-x-models).
2. Set up each VLA's worker environment and checkpoint snapshot. See the Policy
   Server's [YAM guide](https://github.com/frodobots-org/colosseum-policy-server/blob/main/docs/yam.md)
   and [LingBot guide](https://github.com/frodobots-org/colosseum-policy-server/blob/main/docs/lingbot-yam.md).
3. Create the config, then fill in the launcher paths, the joint limits and
   `joint_max_step` matching the Client config, and `robot_notes`:
   ```bash
   mkdir -p local
   cp configs/local-runtime-yam-joint.yaml.example local/local-runtime-yam-agent-joint.yaml
   ```
4. Install the Antigravity CLI, which the Policy Server uses to call Gemini. It
   lands in `~/.local/bin/agy`. No Google sign-in is needed: each call uses the
   Client's `GEMINI_API_KEY`.
   ```bash
   curl -fsSL https://antigravity.google/cli/install.sh | bash
   agy --version
   ```

## Eval Station (one window instead of steps 1–5)

`scripts/eval_gui.py` runs the whole flow below from a single browser page. The page has three
tabs: **Setup** (GPU, CAN, both arms, 3 cameras, Router, AI API keys and the Policy Server, each
with a green tick), **Record** (task form with a live top-camera view, then A and B with live
frames, a step counter and a red STOP button) and **Review** (scores, a speed / smoothness / safety /
precision comparison, preference, and your observations turned into English feedback by Claude Haiku,
then Submit or Discard as in `review_evals.py`).

```bash
cd ~/colosseum-client
uv pip install --python .venv/bin/python -e '.[gui]'   # once
.venv/bin/python scripts/eval_gui.py
# open http://127.0.0.1:8770
```

- It defaults to the joint configs above. It starts the Policy Server (`--server-dir`,
  `--server-config`) and stops it when you press Ctrl-C, which frees the GPU.
- **API keys…** saves the OpenAI, xAI and Anthropic keys to `local/llm-keys.env` (owner-only).
  **Verify** checks each key with its provider, without spending tokens. The Router is offered
  only the LLMs whose key works. If a key fails, the card turns red and names it. The Anthropic
  key is used both for the Claude policy and to write feedback.
- **Bring CAN up** asks for your password in a system pop-up. **Both arms respond** reads each
  motor's registers without powering it.
- **STOP POLICY** (or Esc) ends the current run at once. Even an action already on its way is held
  back. The run is kept up to that step, the arms return to zero, and the evaluation moves on to the next
  policy. **Task done** ends a run the same way. A software button is not an emergency stop, so keep
  the physical stop within reach.
- If the return to zero fails, the page asks you to retry, or to support the arms and release power.

## 0. Check I2RT in the Client environment

```bash
cd ~/colosseum-client
.venv/bin/python -c 'from i2rt.robots.get_robot import get_yam_robot; print("I2RT ready")'
```

If a `uv sync` removed it, reinstall it as in [YAM setup](yam.md#install-and-configure-the-robot-host).

## 1. Start CAN and check the GPU (Terminal 1)

Bring up the CAN interfaces, for example with I2RT's `scripts/reset_all_can.sh`, then:

```bash
ip -br link | grep can
nvidia-smi   # should show no leftover model workers
```

> [!WARNING]
> Stop any teleoperation servers that use the same CAN channels before recording.

> [!CAUTION]
> If there are leftover workers, stop the Policy Server and recorder first.
> Then stop all GPU compute processes with SIGINT, which lets them free GPU
> memory, and check again.

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -INT
sleep 5; nvidia-smi   # if one is still listed: kill -TERM <pid>, and kill -KILL <pid> only as a last resort
```

This only lists compute processes (model workers, Python), not the desktop/Xorg display.

## 2. Start the Policy Server (Terminal 2)

```bash
cd ~/colosseum-policy-server
uv run --no-sync colosseum-policy-local --config local/local-runtime-yam-agent-joint.yaml
```

## 3. Record a new evaluation (Terminal 3)

Load the LLM API keys in the terminal that launches the recorder. The Client
sends only the assigned model's key to the Policy Server.

```bash
cd ~/colosseum-client
source local/llm-keys.env          # sets OPENAI_API_KEY, XAI_API_KEY, ANTHROPIC_API_KEY and GEMINI_API_KEY
.venv/bin/python scripts/record_evals.py configs/robot.yam-joint-llm.yaml --scene '<scene>'
```

Enter the task at the `Instruction:` prompt and confirm robot initialization.
Record A, restore the scene, then record B.

Recordings go to `<evaluation_dir>/<evaluation ID>/<run ID>/`. LLM and VLA runs
both record joint actions.

## 4. Start the review server (Terminal 4)

```bash
cd ~/colosseum-client
.venv/bin/python scripts/review_evals.py --config configs/robot.yam-joint-llm.yaml
```

> [!TIP]
> Leave it open, then open <http://127.0.0.1:8765>. **Save locally** only
> writes local files. **Save + Submit to Router** submits scores and uploads
> videos and the dataset. Don't run `colosseum-robot` separately.

## 5. Review and submit

Refresh the review page, open the evaluation, watch the A/B videos, and enter
both scores (0–100), a preference, and feedback. Then choose:

- **Save locally:** keep a draft.
- **Save + Submit to Router:** publish the result and upload videos and the dataset.
- **Discard:** close the evaluation on the Router without publishing.

## Interrupted runs and upload retry

- A first VLA step that times out usually means the checkpoint is still
  loading. Check the Policy Server's `local-policy-logs/`. Once the worker is
  up, continue the same evaluation:
  ```bash
  .venv/bin/python scripts/record_evals.py configs/robot.yam-joint-llm.yaml --scene '<scene>' --resume ev_<id>
  ```
- If you want a fresh evaluation instead, rerun step 3 without `--resume`. The
  Router closes the old one.
- If you hit CUDA out of memory, stop the Policy Server with Ctrl-C, check
  `nvidia-smi`, and run `kill -INT <pid>` on any leftover worker.
- If the website is missing videos or dataset files after a submit, retry the upload:
  ```bash
  .venv/bin/colosseum-upload-dataset configs/robot.yam-joint-llm.yaml --evaluation-id ev_<id>
  ```

> [!NOTE]
> When you're done, press Ctrl-C in each terminal and confirm `nvidia-smi`
> shows the GPU is free.

## Gemini (`gemini-4-hydrogen`)

Gemini runs on the same Inspect agent as GPT, Grok and Claude, with the same
prompts, robot tools, `joint_pos` actions and safety checks. Only the model call
differs: with `llm_endpoint: antigravity` the Policy Server calls Gemini through
the official Antigravity CLI (`agy`, [install](#policy-server)) with your Google
Gemini API key, which bills that key's Google AI Studio project. Each call runs
`agy -p` in a fresh temporary folder: the camera frames are saved there as PNGs
and attached with `@path`, and the answer must be one robot-tool call. The model
is `gemini-4-hydrogen-<effort>`, for example `gemini-4-hydrogen-medium`. To call
Google's OpenAI-compatible API directly instead, set `llm_endpoint: official`.
See the Policy Server's
[Gemini through the Antigravity CLI](https://github.com/frodobots-org/colosseum-policy-server/blob/main/docs/inspect-agent.md#gemini-through-the-antigravity-cli)
for the options.

**Model name.** The Router registers Gemini for YAM as policyId
`gemini-4-hydrogen-yam`, and the model descriptor it sends to the Client and
Policy Server names `gemini-4-hydrogen` (like `claude-opus-5-5-yam` /
`claude-opus-5-5`). The `-yam` policyId never reaches the Client: A/B runs are
blind, and `policy.json` in each run only holds the descriptor. So:

- The Client picks the Google key by the `gemini-` prefix of `gemini-4-hydrogen`.
- The Policy Server entry must be `name: gemini-4-hydrogen`. A `-yam` name does
  not match the descriptor, and the run fails with `unregistered model`.
- The Policy Server runs it as `gemini-4-hydrogen-<effort>` in `agy`.

The tracked templates (`configs/robot.yam-joint-llm.yaml.example` and the Policy
Server's `configs/local-runtime-yam-joint.yaml.example`) already include Gemini. The
config files you created from them earlier are git-ignored, so add it to them yourself:

1. Client `configs/robot.yam-joint-llm.yaml`, under `llm_api_keys`:
   ```yaml
     google: env:GEMINI_API_KEY
   ```
2. `local/llm-keys.env`: `export GEMINI_API_KEY=...`.
3. Policy Server `local/local-runtime-yam-agent-joint.yaml`, at the end of `models`
   (the same entry as in `configs/local-runtime-yam-joint.yaml.example`):
   ```yaml
     - name: gemini-4-hydrogen
       model_type: llm
       url: https://generativelanguage.googleapis.com/v1beta
       revision: '0'
       action_space: joint_position
       action_dim: 14
       control_hz: 30
       max_horizon: 180
       endpoint: inprocess://inspect-agent
       backend_options:
         robot_type: yam
         control_mode: joint_pos
         llm_endpoint: antigravity
         # Hydrogen thinking levels are low, medium, high and xhigh.
         effort: medium
   ```
   The Policy Server must include the `gemini-` provider support; an older one
   rejects this entry at startup with `invalid model contract`. It must also
   support `llm_endpoint: antigravity`, or the run fails at start-up.
4. Install `agy` on the Policy Server machine ([Policy Server](#policy-server), step 4).

Before the first Gemini trial:

- The Router registers `gemini-4-hydrogen-yam` with these model fields:
  `name: gemini-4-hydrogen`, `url: https://generativelanguage.googleapis.com/v1beta`,
  `revision: '0'`, `action_space: joint_position`, `action_dim: 14`,
  `control_hz: 30`, `max_horizon: 180`, `model_type: llm`. The Policy Server matches
  every field except `control_hz`. `url` and `revision` only identify the model: with
  `llm_endpoint: antigravity` (or `official`) the agent never calls that URL as a relay.
- `max_horizon` is 180 for Gemini (150 for GPT, Grok and Claude). Any other value
  fails the run with `unregistered model`.
- The Client offers Gemini to the Router's `/next` as provider `google` with
  `https://generativelanguage.googleapis.com/v1beta` once `llm_api_keys.google` is set.
- After the first Gemini run, check that the run's `policy.json` shows
  `"name": "gemini-4-hydrogen"`.

## EE control instead of joint control

In the EE setup, the LLMs send end-effector targets through Inspect Robots, and
the Client converts them to joint commands with IK. VLAs are unchanged.

1. Install Inspect YAM EE control in the Client:
   ```bash
   cd ~/colosseum-client
   uv pip install --python .venv/bin/python \
     'inspect-robots @ git+https://github.com/supernoooo/inspect-robots.git@0865dcac2f38dfdd0a4768a68bf4146ef394b69f' \
     'inspect-robots-yam-eef @ git+https://github.com/supernoooo/inspect-robots.git@0865dcac2f38dfdd0a4768a68bf4146ef394b69f#subdirectory=plugins/inspect-robots-yam-eef'
   ```
2. Create `configs/robot.yam-eef-llm.yaml` from `configs/robot.yam-eef-llm.yaml.example`
   and keep its `inspect_eef` bounds. Create `configs/local-runtime-yam-local.yaml`
   from its template and keep the LLMs' EE `control_mode` and `eef_low`/`eef_high`,
   matching the Client bounds. The bounds are Inspect Robots YAM defaults, so check
   them against the rig.
3. Pass both configs explicitly:
   ```bash
   .venv/bin/python scripts/eval_gui.py --config configs/robot.yam-eef-llm.yaml \
     --server-config configs/local-runtime-yam-local.yaml
   ```
   In the separate-terminal flow, use the same two files in steps 2–4.

EE trials need action execution, so don't pass `--no-execute-action`. For LLM
EE runs, `action` is the post-IK joint command and `action.eef_target` is the EE
target.

## CaP-X models

`claude-opus-5-5-capx`, `gpt-6-astra-capx` and `grok-4.7-capx` write Python
that segments objects with SAM3 and moves both arms through IK. They use the
same 14-value joint contract as the joint LLMs. The Client streams head-camera
depth only when the Policy Server asks for it (see
[YAM depth](yam.md#depth-for-cap-x-models)).

1. Install the `capx` extra in the Policy Server. It brings Inspect Robots and
   its CaP-X plugin at a pinned commit, and the joint LLM agents and VLAs keep
   working:
   ```bash
   cd ~/colosseum-policy-server
   uv sync --extra capx
   ```
2. Add the `capx` mapping and the three `-capx` model entries from
   `configs/local-runtime-yam-capx.yaml.example` to
   `local/local-runtime-yam-agent-joint.yaml`. Set `urdf_path` to
   `~/colosseum-client/.venv/lib/python3.12/site-packages/i2rt/robot_models/arm/yam/v1/yam.urdf`
   (absolute path), and check that the model names match the Router's YAM
   registrations.
3. Install the SAM3 server once. Run these commands in the Policy Server
   checkout, not the Client: they use its `servers/sam3` folder. Installing
   SAM3 and downloading its weights means accepting Meta's SAM License.
   ```bash
   cd ~/colosseum-policy-server
   uv venv servers/sam3/.venv --python 3.10
   uv pip install --python servers/sam3/.venv/bin/python -e servers/sam3
   servers/sam3/.venv/bin/python -m sam3_server --port 8114
   ```
   The last command downloads `sam3.pt` (3.45 GB) on its first start. Stop it
   with Ctrl-C once it logs `Uvicorn running`. Keep `sam3_launcher` from the
   example `capx` mapping: the Policy Server then starts SAM3 at the start of
   each CaP-X run and stops it afterwards, so the GPU is free for VLA runs.
4. In the Client config (`configs/robot.yam-joint-llm.yaml`), set
   `deadline_ms: 180000`. CaP-X may take several LLM turns (30–60 s) before its
   first move, and the 30000 ms default stops the run first. Other models are
   not slowed down: this is only the longest wait for one plan.
5. Check the camera USB layout (see
   [USB layout for depth](yam.md#usb-layout-for-depth)). The head camera must
   not share a USB 2.0 bus with a wrist camera.

The Eval Station command does not change. The first step of a CaP-X run waits
while SAM3 loads. The arms are not collision-checked against each other, so
keep the emergency stop within reach.

## harness-bench harnesses

The Policy Server can also run three training-free agent harnesses from
harness-bench on the 14-value YAM joint contract and the 6-value SO-101
contract: Show-Harness
(`<llm>-show-harness`), uni-robot-agent (`<llm>-uni-agent`) and AMP1
(`<llm>-amp1-basic`), with Claude or GPT as `<llm>`, for example
`claude-fable-5-2-show-harness`. Each runs its own control loop and model calls
in its own environment on the Policy Server; the Client sends the same three
camera images and joint state as for the joint LLMs and needs no new install.
See the Policy Server's
[harness guide](https://github.com/frodobots-org/colosseum-policy-server/blob/main/docs/harnesses.md)
for what each harness does and which harness-bench harnesses cannot run on this
rig (those that need depth on every camera or camera poses).

The Router does not register these names, so they are evaluated in the
**Harness Eval Station**: the Eval Station started with `--harness`. It is the
same window (setup checks, live A/B recording, blind scoring, review), with
these differences:

- It always runs offline, with a local stand-in for the Router: each evaluation
  picks two **harness** policies from the Policy Server config as A and B,
  choosing the ones that have finished the fewest runs so far, so a few evals
  try every harness on the robot. It never picks a VLA or
  another LLM policy, even if the config lists one. The policies behind A and
  B are revealed only after the result is kept, and nothing is uploaded.
- The Online/Offline switch is hidden, and the GPU check is skipped. The Router
  check becomes **Local test router**: the fake router on this computer, listing
  the harnesses it pairs and how many runs each has finished.
- All setup checks run when the station starts (they only read: no motor power,
  no GPU), which also starts the Policy Server.
- The live view shows every camera: the top one, with the wrist cameras beside
  it.
- The only key is the **Anthropic API key**: every harness runs on Claude and
  calls the Claude API with it. A Claude subscription (Claude Code login) does
  not replace the key: the harnesses are separate programs calling the API,
  uni-robot-agent included, which runs Claude Code through the Agent SDK. The
  login still writes the review feedback when no key is saved.
- An eval does not start unless the Client's `deadline_ms` is at least 600000.

1. Set up the harness environments and the Policy Server config as described in
   the harness guide: copy `configs/local-runtime-yam-harness.yaml.example` (or
   the SO-101 one) to `configs/local-runtime-yam-harness.yaml` and fill in the
   rig's joint limits. Both examples list only harnesses, each on Claude Fable
   5.2 at medium effort, so a pair differs only in the method.
2. In the Client config, set `deadline_ms: 600000`. The harnesses may think for
   minutes before a move; the 30000 ms default ends the run first.
3. Start the Harness Eval Station:
   ```bash
   .venv/bin/python scripts/eval_gui.py --harness --config configs/robot.yam-joint-llm.yaml
   ```
   Without `--server-config` it uses the Policy Server's
   `configs/local-runtime-<robot>-harness.yaml`. Paste the Anthropic API key
   under **API keys…**. The harnesses call their model APIs, so the rig needs the
   internet.

The plain Eval Station can still pair a harness with other local policies, for
example a VLA: start it with `--offline --offline-llms` and a config that lists
both.

On an SO-101 rig the same station runs the three harnesses above and ORAH
(`<llm>-orah`, for example `claude-fable-5-2-orah`) with the Policy Server's
`configs/local-runtime-so101-harness.yaml.example`; pass your SO-101 Client
config to `--config`. ORAH explores before its attempt, so give it a generous
`max_llm_calls` and `deadline_ms` as above.

A harness ends its run itself (its own final check, `finish`, or
`finish_episode`) and then holds the arms where they are; press **Task done** to
end the run and score it. Its own verdict never counts as success. Each run's
harness record (model calls, its stop reason, the harness's own logs) is in the
Policy Server's `agent-logs/`.

## Agent harness models

The Router can assign robot agent harnesses that the Policy Server runs
locally (see the Policy Server's `docs/harnesses.md`). Their names end in the
harness: `claude-fable-5-2-show-harness`, `-uni-agent` and `-amp1-basic` on YAM
(14 joint values) and SO-101 (6), and `claude-fable-5-2-orah` on SO-101 only.
Each is registered with `url: https://api.anthropic.com/v1`,
`revision: harness-bench-3f04a1e`, `action_space: joint_position`,
`control_hz: 30` and `max_horizon: 150`, and the Policy Server config must
list the same values.

When the Router assigns one, the Client:

- sends the Anthropic API key from `llm_api_keys`. A harness calls the Claude
  API itself, so a Claude Code login (`llm_account_logins`) cannot run it: the
  trial stops before the robot moves if no key is set;
- waits up to 600000 ms for each plan, whatever `deadline_ms` says, because a
  harness may think for minutes before a move;
- expects joint control, even when an SO-101 config sets
  `llm_control_mode: eef_delta_pose`.

The Eval Station command does not change. Keep the emergency stop within reach:
a harness plans its own motions.
