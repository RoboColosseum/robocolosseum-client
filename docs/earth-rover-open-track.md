# Earth Rover Open track: running A/B comparisons from the operator page

The Open track compares two policies on the same instruction, from the same start, run back to back. The evaluator scores each run and says which was better. On the rover this is run from the operator page (`colosseum-rover-ui`). When the session's track is **Open (A/B pair)**, the page shows the comparison as steps instead of raw questions:

**Instruction → Trial A → Drive back → Trial B → Compare → Submitted**

Rover comparisons are **not blind**: the operator picks what to evaluate. Each side's model is shown as soon as it loads: first the provider (from the "Prepared model" line), then the model name from the run's `policy.json`.

## Before a session
- **Policy Server** (`colosseum-policy-local`) with the rover LLMs configured. The Router pairs two enabled Open deployments for `earth_rover_mini_plus` and decides which runs first.
- **Provider keys** live on the computer that runs the page. The robot config references them by name, for example:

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
1. **Connect** the rover, **List missions**, choose the mission and the destination checkpoint, set **Track: Open (A/B pair)**, then **Start session**.
2. **Instruction.** Write what the rover should do, or click a suggestion. Suggestions name the destination checkpoint; your last few instructions are kept too. The scene is remembered per rover. **Start comparison** sends both.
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

## What the page reads
`/api/state` carries `session_track` and a `comparison` object:
- the instruction, scene, difficulty, preference, feedback and submitted flag, plus the upload progress;
- per side:
  - the model and provider;
  - the start and end GPS fixes, plus the path, sampled every 0.5 s while the trial holds the rover;
  - the time taken, the distance driven, the distance left to the destination, how the trial ended, and the score.

Each pending question carries a `kind` (instruction, scene, restore, confirm, score, difficulty, preference, feedback, continue) and a `side`. Questions of any other kind fall back to the generic prompt card. Fine-tune sessions are unchanged.
