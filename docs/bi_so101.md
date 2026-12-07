# Bimanual SO-ARM101

`robot_type: bi_so101` drives **two SO-ARM101 follower arms** as one robot through
[LeRobot](https://github.com/huggingface/lerobot)'s Feetech driver, with the same
conventions as LeRobot's `bi_so_follower`. Each arm runs the single-arm
[SO-ARM101 driver](so101.md), so motion limits, connection retries, camera recovery,
return to start and torque release behave exactly as on one SO-101.

Status: implemented and tested in software (fake followers, synthetic robot); not
yet validated on physical hardware. Report anything that behaves differently on
your rig.

## Contract

- Absolute `joint_position`, **12 values** at 30 Hz, in LeRobot `bi_so_follower` order:
  `left_shoulder_pan, left_shoulder_lift, left_elbow_flex, left_wrist_flex,
  left_wrist_roll, left_gripper`, then the same six for the right arm.
- Joint angles are **degrees** about each arm's calibrated mid-range
  (`use_degrees=True`); grippers are their opening in **[0, 100]** (0 closed, 100 open).
- Observations send `joint_position` (10 values: left five, right five) and
  `gripper_position` (2 values: left, right). There is no Cartesian pose.
- Cameras: `head_image` (fixed top or front scene camera), `left_image` (left wrist),
  `right_image` (right wrist). RGB, 640x480 at 30 FPS by default.
- LeRobot exports name the dimensions `left_shoulder_pan.pos` ... `right_gripper.pos`,
  as datasets recorded with `lerobot-record --robot.type=bi_so_follower`.
- Left and right are the arms as seen from behind the robot, facing the workspace.

## What you need

- Two SO-ARM101 **follower** arms (leader arms are not used), each on its own USB
  serial adapter, firmly mounted on one table.
- Three cameras: one fixed camera that sees both arms and the workspace, and one
  wrist camera per arm. A RealSense or any UVC webcam works.
- A Linux computer (Ubuntu 22.04 or newer) with Python 3.12, `uv` and `ffmpeg`.
  The Policy Server ([robocolosseum-policy-server](https://github.com/RoboColosseum/robocolosseum-policy-server))
  runs on the same computer.
- From the RoboColosseum team: a Client token and your institution name, and the
  LLM keys for the models you will run.

## 1. Install

```bash
git clone https://github.com/RoboColosseum/robocolosseum-client.git
cd robocolosseum-client
uv sync --python 3.12 --extra so101
cp configs/robot.bi_so101.yaml.example configs/robot.bi_so101.yaml
```

The bimanual robot uses the same `so101` extra (LeRobot 0.6 with Feetech and
RealSense support). Add your user to the `dialout` group so it can open the
serial ports, then log out and back in:

```bash
sudo usermod -aG dialout "$USER"
```

## 2. Find the ports

Plug in one arm at a time and note its stable path:

```bash
ls -l /dev/serial/by-id/
```

Put the left arm's path in `adapter_config.left_port` and the right arm's in
`right_port`. Use the `/dev/serial/by-id/...` paths, not `/dev/ttyACM0`: the
numbers can swap after a reboot, which would swap the arms.
`.venv/bin/lerobot-find-port` also identifies a port by asking you to unplug it.

## 3. Calibrate both arms

Calibrate once with LeRobot's bimanual command, using the id you put in
`adapter_config.robot_id`:

```bash
.venv/bin/lerobot-calibrate --robot.type=bi_so_follower --robot.id=bimanual \
  --robot.left_arm_config.port=/dev/serial/by-id/YOUR_LEFT_FOLLOWER_ARM \
  --robot.right_arm_config.port=/dev/serial/by-id/YOUR_RIGHT_FOLLOWER_ARM
```

It calibrates the left arm, then the right. LeRobot 0.6 writes
`bimanual_left.json` and `bimanual_right.json` to
`~/.cache/huggingface/lerobot/calibration/robots/so_follower/`, where the Client
finds them. Calibrating each arm on its own with
`--robot.type=so101_follower --robot.id=bimanual_left` (then `_right`) writes the
same files. If you keep calibrations elsewhere, set `calibration_dir` (or
`HF_LEROBOT_CALIBRATION`) for both LeRobot and the Client.

The Client never starts LeRobot's interactive calibration: an uncalibrated arm,
or one whose motors no longer match its calibration file, fails at start-up.

## 4. Joint limits

Fill in `left_joint_low`, `left_joint_high`, `right_joint_low` and `right_joint_high`:
five numbers each, in degrees, for shoulder_pan, shoulder_lift, elbow_flex,
wrist_flex and wrist_roll. Commands outside them are clamped, not rejected.

To measure them, release torque, move each joint slowly through the range the
arm may safely use on your table (clear of the table, the other arm and the
cameras), and read the positions, for example with `lerobot-teleoperate` and a
leader arm, or a short script around LeRobot's `SOFollower.get_observation()`.
Keep a few degrees of margin from anything the arm could hit. Placeholder nulls
deliberately fail before any motor is powered.

## 5. Cameras

```bash
ls -l /dev/v4l/by-id/          # webcams: use the ...-video-index0 paths
.venv/bin/lerobot-find-cameras # lists RealSense serials and OpenCV indices
```

Put the top camera in `head_image` and the wrist cameras in `left_image` and
`right_image`. A numeric ID longer than four digits opens as a RealSense serial;
anything else is a V4L2 index or path (`camera_types` overrides that).
The right wrist camera is opened by the right arm's driver and the others by the
left arm's (`right_cameras` changes that). Two cameras streaming 640x480 at 30 FPS
can saturate one USB 2.0 hub: spread them over separate ports if frames stall.

## 6. Router settings

Fill in `token`, `institution`, `scene` (one line describing the table and
room) and `evaluator` (your name). Keep `router_url`, `robot_type: bi_so101`,
`track: 1` and `control_hz: 30`.

`llm_api_keys` lists the keys for the LLMs registered for bi_so101 (the example
explains which key goes with which model). Each key stays on this computer and goes
only to your local Policy Server; the Router never receives it. Dream-1 needs no
key here: its Dream Labs key is set on the Policy Server.

## 7. Dry run without hardware

Set `test: true`, start the Policy Server, then:

```bash
.venv/bin/colosseum-robot configs/robot.bi_so101.yaml
```

The synthetic robot answers with the real 12-value contract, so this checks the
token, the Router assignment and the Policy Server without moving anything.
Test trials are marked as tests and never count on the leaderboard.

## 8. First real trial

Set `test: false`. Place both arms in their rest pose, then:

```bash
# Reads both arms and all cameras and asks the model for actions, but sends no motor commands:
.venv/bin/colosseum-robot configs/robot.bi_so101.yaml --no-execute-action
# After checking the observations and actions look right:
.venv/bin/colosseum-robot configs/robot.bi_so101.yaml
```

Follow the prompts: type the instruction, confirm the physical trial, watch it,
score it, and submit. Keep the arms' power switch within reach: a software stop
is not an emergency stop.

## Motion and shutdown

- An action that is not twelve finite numbers is rejected before either arm moves.
- Each arm's joints are clamped to its own limits and grippers to [0, 100].
- Starting a trial enables torque on both arms at their current pose; nothing is
  homed. Optional `start_poses` (twelve numbers per model key) moves both arms
  to a fixed pose before a given model takes over.
- At the end of every trial, including errors and Ctrl-C, each arm returns to
  the pose measured at start-up and releases torque. If one arm fails to return,
  the other still returns and both release torque; the trial reports the failure.
- Limits and start poses of both arms are checked before either arm is powered.

The browser Eval Station (`scripts/eval_gui.py`) supports YAM and single-arm SO-101
only; run bimanual trials with `colosseum-robot`.
