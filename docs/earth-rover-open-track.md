# Earth Rover Open track: running A/B comparisons from the operator page

The Open track compares two policies on the same instruction, from the same start, run back to back. The evaluator scores each run and says which was better. On the rover this is run from the operator page (`colosseum-rover-ui`), which has one page per track:

| URL | Page |
|---|---|
| `http://127.0.0.1:8770/` | Landing page: pick a track |
| `http://127.0.0.1:8770/open` | **Open track**: an instruction written on the spot, two models, A/B |
| `http://127.0.0.1:8770/fine-tuning` | **Fine-tune track**: a mission's fixed task, one policy per trial (`/fine-tune` redirects here) |

Each page fixes its track, so there is no track selector; the switch under the title (as on the RoboColosseum site) moves between them. Both pages talk to the same operator process: a session started on one page shows a notice on the other.

On the Open page the comparison is shown as steps instead of raw questions:

**Instruction → Trial A → Drive back → Trial B → Compare → Submitted**

Rover comparisons are **not blind**: the operator picks what to evaluate. Each side's model is shown as soon as it loads: first the provider (from the "Prepared model" line), then the model name from the run's `policy.json`.

## Before a session
- **Router and Policy Server URLs.** Paste them in the **Router and model** section of the page and press **Apply**; no config edit or restart is needed.
  - Router: a browser address (`https://router.example.com`, any path is dropped), a `wss://` URL, or a bare host. It becomes the Client's `wss://` Router URL; `http://` becomes `ws://`.
  - Policy Server: the local `colosseum-policy-local` that loads the models, for example `ws://127.0.0.1:8010` (a bare `host:port` gets `ws://`). Leave it empty for remote inference (the Fine-tune track's default).
  - The change is refused while a session runs. It lasts until the page process restarts; `robot.yaml` stays the default.
  - The section also shows whether a client token is set and which LLM providers have keys, so a missing key is visible before starting.
- **Policy Server** (`colosseum-policy-local`) with the rover LLMs configured. The Router pairs two enabled Open deployments for `earth_rover_mini_plus` and decides which runs first.
- **Secrets live in the Client's `.env`**, on the computer that runs the page:

  ```dotenv
  OPENAI_API_KEY=...
  ANTHROPIC_API_KEY=...
  FRODOBOTS_SDK_TOKEN=...
  COLOSSEUM_CLIENT_TOKEN=...   # optional: used when robot.yaml has no real token
  COLOSSEUM_INSTITUTION=...    # optional: the token's institution, used when robot.yaml has a placeholder
  ROBOCOLOSSEUM_ROUTER_URL=... # the Router address, used when robot.yaml has no router_url
  FRODOBOTS_API_URL=...        # the FrodoBots API base URL, used when adapter_config has no frodobots_api_url
  ```

  `colosseum-rover-ui --env-file PATH` loads it (default `./.env`) before reading the config. Variables already set in the shell win, and values are never printed. A session refuses to start without a client token.
- **Provider keys** are referenced by name from the robot config, for example:

  ```yaml
  llm_api_keys:
    openai: env:OPENAI_API_KEY
    anthropic: env:ANTHROPIC_API_KEY
  ```

  - The Router only learns which providers the Client can serve, never the keys.
  - The Client sends the assigned model's key straight to the local Policy Server for that one trial.
  - From mainland China, the official provider APIs may be unreachable. A relay (like the YAM one) is needed there, with the relay key on that computer.
- **Ride:** `keep_ride_after_trial: true` in `adapter_config`, so Trial B reuses Trial A's ride and the drive back works between them.

## A comparison, step by step
1. Open **`/open`**, paste the Router and Policy Server URLs if needed and **Connect** the rover. The Open track page has no mission or motion pickers: the ride opens on the rover's first mission with checkpoints, its last checkpoint is the GPS destination given to the models, and the rover always executes the models' actions (the line under the instruction box says which mission was picked). Neither page has a motion picker any more; to observe without motion, run `colosseum-robot --no-execute-action`. The Fine-tune track page still has the mission and checkpoint pickers, since its tasks come from a mission.
2. **Instruction.** On `/open`, write what the rover should do in the **Instruction for the models** box, above **Start Open session**, in English (for example *"Drive to the tree and stop next to it."*), or click a suggestion; your last few instructions are kept. The scene is remembered per rover. **Start Open session** sends both to the Router with the session, so the comparison goes straight to Trial A. A session started without one (such as **Next comparison: other leg**) asks for it in the comparison card instead.
3. **Trial A.** Check that the rover is at the start, facing the route, with nobody in its way. **Start Trial A**, then confirm **Start**.
   - While it runs, the page shows the model, a timer, the distance to the destination and the distance driven.
   - **STOP** aborts the trial.
4. **Score A** on the 0–4 navigation rubric. After A, give the **difficulty** (1–10, once per comparison).
5. **Drive back.** Drive the rover to where Trial A started (the blue dot on the map) with the d-pad or WASD, looking at the camera at every move.
   - The chip shows the distance from A's start: green within 5 m, amber beyond.
   - It never blocks you, since GPS can be off by about 5 m.
   - Never drive on GPS alone.
6. **Trial B** and **Score B**, as for A.
7. **Compare.** Both trials sit side by side: score, how it ended, time, distance driven, and distance left to the destination. Choose **A was better / About the same / B was better** (first by score, then by how cleanly and safely it drove, then by time), add feedback, and **Submit comparison**.
8. **Submitted.** The result goes to the Router first; the recordings upload after it.
   - **Next comparison: other leg** starts a new session to the other end of the route. On an out-and-back mission (checkpoint 1 → 2 → 3 = 1) that means one drive back per comparison.
   - Once the session has ended, **New comparison, same destination** starts another comparison to the same checkpoint.

Each A/B comparison takes about 8–9 minutes: two trials of about 100 s each, the drive back, and scoring.

## Run a model on the rover (AI drive)
The Open page puts four steps beside the live camera:
1. **Write the instruction**, such as "Drive to the tree and stop next to it".
2. **Pick the model.**
3. **Connect the rover.** This uses `/sdk/token`, which gives you the camera and the d-pad. No ride is created and nothing is recorded.
4. **Start.**

Pressing Start:
- Calls FrodoBots `/sdk/start_ride` with the RoboColosseum fields:
  ```json
  {"bot_slug": "your-bot-slug",
   "robocolosseum": {"model": "gpt-6.2-astra", "prompt": "Drive to the tree and stop next to it.", "run_id": "rc-20261201-143200-a1b2"}}
  ```
  The ride is a prompt ride, with no mission, and the FrodoBots recording starts.
- Hands the rover to the model.
- Calls `/sdk/end_ride` when the model calls `done` or `give_up`, at a limit, or on STOP. The recording stops and the page returns to the preview.

The video drops for a few seconds when the link moves to the ride's channel (`ride_<id>`) and back.

A FrodoBots API that still needs a mission answers 404 "Mission not found". The client then opens the ride on `adapter_config.mission_slug`, or on the bot's first SDK-enabled mission, still sending the fields.

Each drive leaves a record in `<evaluation_dir>/ai-drives/<run_id>.json`:
- the FrodoBots ride id;
- the model, the prompt and the mission (if any);
- the outcome and every step;
- the camera recordings, in `<evaluation_dir>/ai-drives/<run_id>/front.mp4` and `rear.mp4`.

### Recording, scoring and sending a drive

While the ride is open, the page records the front and rear cameras itself, from the frames the link already decodes, so nothing waits for the FrodoBots recording. Each camera is written at a fixed 10 fps (H.264 MP4, native resolution): frame `i` shows the rover at the recording's `first_frame_at + i / 10`. When a stream stalls, its last frame repeats; the record counts how many frames were new. Recording needs ffmpeg and `recording: true` in the robot config; with it on, the page also captures the rear camera, though no model reads it.

When the drive ends, **Score this drive** appears under the model run. One model per drive:
1. **Result:** Success (every instruction done) or Failure.
2. **Partial progress** (failures only): 0–100.
3. **Comment:** what happened.
4. **Send to the Router.**

The page then registers the drive on the Router as an individual drive (`POST /api/eval/individual`, client token), uploads both recordings, and submits it. The Router adds the FrodoBots ride's GPS track and drive commands, and keeps the drive unpublished until a Router admin approves it. A failed send keeps the score; **Send again** repeats it, and every step is idempotent. The score and the Router's drive id are written into the drive's record. A drive that opened no ride, or has no recording, cannot be sent.

The Router's A/B evaluation is separate. It is folded under **Router evaluation (A/B)** at the bottom of the page.

The model picker shows one driver per model in `MODELS` (`src/colosseum_client/rover_harness/models.py`), so it grows as models are added. Each model is a `ModelSpec` with its own model ID, API key variable, effort and prompt notes. The `provider` field picks the adapter that talks to that provider's API. For now the list is hard-coded:

| Driver | Model | Key in the client `.env` | Adapter |
|---|---|---|---|
| Claude Opus 5.5 | `claude-opus-5-5` | `ANTHROPIC_API_KEY` | `anthropic`: Messages API, strict tools, server-side fallbacks (`fallbacks: "default"`) |
| GPT-6.2 Astra | `gpt-6.2-astra` | `OPENAI_API_KEY` | `openai`: Responses API, strict tools, `tool_choice: required`, `store: false` |
| Gemini 4 Hydrogen | `gemini-4-hydrogen` | `GEMINI_API_KEY` | `google`: Gemini API (`google-genai`), function calling `mode: ANY`, `thinking_level: LOW` |

All run at low effort (`effort` / `reasoning.effort` / `thinking_level`).

To add a model of a provider that already has an adapter, add one `ModelSpec` to `MODELS`. A new provider (xAI, …) needs a `Harness` subclass with `make_client` and `decide`, registered in `ADAPTERS`. The loop, the tools and the limits stay shared.

Install the SDKs with `pip install -e '.[ai-drivers]'`, fill the key, and restart the page (it reads `.env` at start). Gemini needs Python 3.11+ (google-genai 3 does not install on 3.10).

Both share one stop-and-look loop (`rover_harness/base.py`):
- **When it sends a picture.** The video reaches the client 1 to 3 s late. After a move, the front picture is taken once the camera view is still: two distinct frames 0.2 s apart look the same, or after 4 s at most. The model never sees the rover still moving. Each move's effect is reported as how much the view changed (barely, a little or a lot), next to the approximate GPS and compass. Three forward moves that barely change the view trigger a stuck-or-slipping warning. The rear camera goes in only after the model asks for it.
- **The tools.** The model answers each step with exactly one tool call:
  - `drive(forward, turn, seconds, note)`: forward -0.3 to 0.6, turn -0.6 to 0.6 (positive = left), 0.2 to 3 s. The prompt asks for a careful driver's speeds: faster and longer on open ground, uphill or on grass (where slow wheels slip), slow and short near anything.
  - `look(camera, wait_seconds, note)`: stay still; front, rear or both cameras next step; wait up to 5 s.
  - `done(note)` and `give_up(note)`: end the run.

  A call outside those ranges is sent back to the model to fix. Three replies in a row without a valid call stop the run.
- **How it moves the rover.** A `drive` is streamed at 10 Hz through the page's drive thread, the same one the d-pad uses, then a confirmed stop. The d-pad and **Start Open session** are disabled while a model drives.
- **GPS is a hint, not a fact.** The system prompt tells every model that GPS can be off by several metres and jump while the rover is still, and that the compass can be off by tens of degrees. GPS position, metres moved, distance and bearing to the start, and compass changes are all labelled approximate. The pictures come first, then the list of earlier moves.
- **Every earlier move.** Each step lists:
  - all moves since the start, one compact line each;
  - the last 12 moves with the model's note and what each move did;
  - totals since the start: seconds forward and in reverse, rotations, turning time, and the compass change.

  This lets the model retrace its path.
- **Each request stands alone.** It holds the instruction, the rover's GPS, compass and battery, the last 12 steps (each with the model's note and what it did: GPS metres, compass degrees), and the picture(s).
- **What stops it.**
  - **STOP** or Space; Disconnect.
  - `done` or `give_up`.
  - 60 steps or 10 minutes.
  - An API error. On a 429 it stops; do not top up credits.
  - A rover that does not confirm a stop.
  - The page stops polling for 6 s.

  The rover gets a confirmed stop whenever a run ends.

The card shows the live status, the last picture the model got, steps, time, tokens, and each step's tool call and note. Endpoints:
- `POST /api/harness/start {model: <ModelSpec id>, instruction}`: start_ride, the drive, then end_ride.
- `POST /api/harness/stop`.
- `GET /harness/picture.jpg`.

`/api/state` carries:
- `harness.drivers`: each model's id, label, provider, model ID, key variable and whether the key is set.
- `harness.active`.
- `harness.ride`: phase, run_id, ride_id, mission, error and the record path.
- `harness.run`.

## What the page reads
`/api/state` carries `session_track`, an `endpoints` object (`router_url`, `api_url`, `policy_server_url`, `client_token`, `llm_providers`; set with `POST /api/endpoints {router, policy}`) and a `comparison` object:
- the instruction, scene, difficulty, preference, feedback and submitted flag, plus the upload progress;
- per side:
  - the model and provider;
  - the start and end GPS fixes, plus the path, sampled every 0.5 s while the trial holds the rover;
  - the time taken, the distance driven, the distance left to the destination, how the trial ended, and the score.

Each pending question carries a `kind` (instruction, scene, restore, confirm, score, difficulty, preference, feedback, continue) and a `side`. Questions of any other kind fall back to the generic prompt card. Fine-tune sessions are unchanged.
