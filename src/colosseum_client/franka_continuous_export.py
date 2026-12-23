"""Integrated continuous export. All source files remain read-only."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .franka_continuous import align, CAMERAS, EXPECTED_ITEMS, IMAGE_MAX_AGE_NS
from .continuous_video import STORAGE, validate_segments, encode_training, source_path

FORMAT = "franka-continuous-30hz-v1"
LEGACY_FORMAT = "franka-continuous-100hz-v1"
PACKAGE_FORMAT = "franka-30hz-physical-v2"

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""): h.update(block)
    return h.hexdigest()


def source_file(root, name):
    root = Path(root)
    path = root / name
    if (Path(name).is_absolute() or '..' in Path(name).parts or root.is_symlink()
            or not path.resolve().is_relative_to(root.resolve())
            or any(p.is_symlink() for p in [path, *path.parents] if p != root.parent)):
        raise ValueError('Unsafe source file path: ' + name)
    return path


def source_video_manifest(marker):
    names = marker.get('source_video_files', [])
    if not isinstance(names, list) or len(set(names)) != len(names):
        raise ValueError('Invalid source video manifest')
    if names and marker.get('source_image_storage') != STORAGE:
        raise ValueError('Unexpected source video cleanup')
    for name in names:
        p = Path(name)
        if (name not in marker['source_hashes'] or p.is_absolute() or '..' in p.parts
                or not p.parent.name.endswith('_frames') or not p.name.startswith('segment-')
                or p.suffix != '.mp4'):
            raise ValueError('Unsafe source video cleanup manifest')
    if marker.get('source_image_storage') == STORAGE and not names:
        raise ValueError('Missing source video manifest')
    return set(names)

def load_sources(path):
    root = Path(path) / "roboeval"
    status = read(root / "recording.json")
    if status.get("format_version") not in (FORMAT, LEGACY_FORMAT) or status.get("complete") is not True:
        raise ValueError("Continuous source incomplete or unsupported")
    if not status.get("trial_completed"):
        raise ValueError("Continuous trial did not close normally")
    setup = read(root / "setup.json")
    clock = read(root / "clock.json")
    arm = root / "arms" / setup["arm_id"]
    streams = {name: rows(arm / (name + ".jsonl")) for name in ("state","policy","command","execution")}
    frame_paths = {c: arm / "wrist_frames" if c == setup["wrist_camera"] else root / "shared/cameras" / (c + "_frames") for c in CAMERAS}
    frames = {c: rows(arm / "wrist.jsonl" if c == setup["wrist_camera"] else root / "shared/cameras" / (c + ".jsonl")) for c in CAMERAS}
    for name, records in streams.items():
        if len(records) != status["counts"][name]: raise ValueError("Source count mismatch: " + name)
    for camera, records in frames.items():
        key = "wrist" if camera == setup["wrist_camera"] else camera
        if len(records) != status["counts"][key]: raise ValueError("Frame count mismatch")
        if [r["frame_index"] for r in records] != list(range(len(records))): raise ValueError("Noncontiguous frames")
        if any(r.get('source_id') != r['frame_index'] for r in records):
            raise ValueError('Source ID/frame index mismatch')
        if status.get("image_storage") == STORAGE:
            validate_segments(frame_paths[camera], records)
        elif any(not (frame_paths[camera] / ("%06d.png" % r["frame_index"])).is_file() for r in records): raise ValueError("Missing source PNG")
        ticks = [r["captured_ns"] for r in records]
        if len(ticks) < 2 or any(b <= a or b-a > 100_000_000 for a,b in zip(ticks,ticks[1:])): raise ValueError("Broken continuous video clock")
        if (len(ticks)-1)*1e9/(ticks[-1]-ticks[0]) < 25: raise ValueError("Camera rate below approximately30FPS requirement")
    if not streams["execution"]: raise ValueError("No execution evidence")
    action_space = streams["execution"][0]["action_space"]
    aligned = align(states=streams["state"], policies=streams["policy"], commands=streams["command"],
        executions=streams["execution"],frames=frames,end_ns=status["end_ns"],
        action_space=action_space,clock_id=clock["clock_id"],fps=30)
    aligned["quality"]["camera_sources"] = {}
    for camera, records in frames.items():
        sequences=[r["source_sequence"] for r in records]
        gaps=[(b-a) % (2**32) for a,b in zip(sequences,sequences[1:])]
        if any(g==0 or g>100000 for g in gaps): raise ValueError("Reordered camera source sequence")
        ticks=[r["captured_ns"] for r in records]
        aligned["quality"]["camera_sources"][camera]=dict(driver_sequence_gaps=sum(g-1 for g in gaps),
            frames=len(records),max_capture_gap_ns=max(b-a for a,b in zip(ticks,ticks[1:])),
            observed_fps=(len(ticks)-1)*1e9/(ticks[-1]-ticks[0]))
    aligned["quality"]["state_repeated_component_samples"] = sum(a["component_sources"]==b["component_sources"]
        for a,b in zip(streams["state"],streams["state"][1:]))
    # Preserve original physical-calibration limitations; require evidence, not fabricated substitutes.
    from .franka_roboeval import load_setup, diagnostic_errors
    from .franka_roboeval_shared import validate_aperture
    load_setup(root / "setup.json")
    validate_aperture(setup["gripper_calibration"])
    calibration = read(root / "camera-calibration.json")
    outcome = read(root / "shared/outcome.json")
    inference = rows(root / "shared/inference.jsonl")
    events = rows(root / "shared/operator.jsonl")
    if outcome["clock_id"] != clock["clock_id"]: raise ValueError("Outcome clock mismatch")
    if not inference or not events: raise ValueError("Missing inference/operator evidence")
    from .franka_roboeval_shared import B6_FIELDS, B6_VALUES, score_stage
    labels = outcome.get("labels", {})
    score = outcome.get("score_0_100")
    stage = score_stage(score)
    if labels.get("stage") != stage["id"] or any(labels.get(k) not in B6_VALUES for k in B6_FIELDS):
        raise ValueError("Incomplete B6 labels/score")
    if {r.get("clock_id") for r in [*inference,*events]} != {clock["clock_id"]}:
        raise ValueError("Shared stream clock mismatch")
    names = {r.get("event") for r in events}
    if not {"episode_start","episode_end","reset_start"} <= names or not {"reset_end","reset_failed"} & names:
        raise ValueError("Incomplete episode/reset lifecycle")
    for event in events:
        if not isinstance(event.get("timestamp_s"),(int,float)):
            raise ValueError("Missing operator timestamp")
    for call in inference:
        if call.get("error") is None:
            if not call["observation_time_s"] <= call["request_sent_s"] <= call["action_ready_s"]:
                raise ValueError("Invalid inference timeline")
    if set(calibration["cameras"]) != set(CAMERAS): raise ValueError("Incomplete camera calibration")
    from PIL import Image
    for camera in CAMERAS:
        size = frames[camera][0]["size"]
        if calibration["cameras"][camera]["recorded_image_size"] != size:
            raise ValueError("Camera calibration/image dimensions mismatch")
        if status.get("image_storage") != STORAGE:
            with Image.open(frame_paths[camera] / "000000.png") as image:
                if list(image.size) != size: raise ValueError("Source pixels/frame dimensions mismatch")
    if set(r["plan_id"] for r in inference if r.get("error") is None) != set(r["plan_id"] for r in streams["policy"]): raise ValueError("Inference/policy mismatch")
    for state in streams["state"]:
        if diagnostic_errors(state["diagnostics"]): raise ValueError("Invalid diagnostics")
        for field, size in [("joint_velocity_rad_s",7),("ee_position_m",3),("ee_quaternion_wxyz",4),("joint_torque_nm",7),("external_joint_torque_estimate_nm",7),("gripper_position",1)]:
            import math
            if len(state[field]) != size or not all(math.isfinite(x) for x in state[field]): raise ValueError("Invalid state field: " + field)
        if abs(state["gripper_motor_current_a"] - state["gripper_motor_current_raw"]*.01) > 1e-6: raise ValueError("Current units mismatch")
    return root, setup, streams, frames, frame_paths, aligned, calibration

def export_continuous_trial(path, cameras, *, task, metadata):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .lerobot_export import export_trial
    from .franka_roboeval_shared import encode_timestamped_video
    path = Path(path)
    if set(cameras) != set(CAMERAS): raise ValueError("Continuous export requires all three cameras")
    if (path / "png-cleanup.json").exists():
        output = path / "lerobot"
        marker = read(output / "meta/colosseum.json")
        validate_cleaned_source(output)
        if marker.get("run_id") != metadata.get("run_id") or marker.get("task") != task:
            raise ValueError("Cleaned export metadata differs")
        return output
    root, setup, streams, frames, frame_paths, aligned, calibration = load_sources(path)
    video_storage = read(root / "recording.json").get("image_storage") == STORAGE
    source_hashes = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
    signature = hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest()
    destination = path / "lerobot"
    if destination.exists():
        marker = read(destination / "meta/colosseum.json")
        if marker.get("package_format") != PACKAGE_FORMAT or marker.get("format_version") != FORMAT or marker.get("continuous_source_sha256") != signature or marker.get("run_id") != metadata.get("run_id") or marker.get("task") != task: raise ValueError("Existing export differs from continuous source")
        for name, digest in marker["files"].items():
            if sha(destination / name) != digest: raise ValueError("Existing export changed")
        validate_export(destination, metadata.get("run_id"))
        return destination
    with tempfile.TemporaryDirectory(prefix=".continuous-export-",dir=path) as temporary:
        work = Path(temporary)
        raw = work / "training"; raw.mkdir()
        state_by_id = {s["source_id"]:s for s in streams["state"]}
        for camera in CAMERAS: (raw / camera).mkdir()
        training = []
        for row in aligned["rows"]:
            state = state_by_id[row["state_source_id"]]
            training.append(dict(frame=row["index"],seconds=row["timestamp"],joints=row["joint_position_rad"],
                gripper=state["gripper_position"],cartesian_position=state["ee_position_m"],action=row["action"]))
            for camera in (() if video_storage else CAMERAS):
                source = frame_paths[camera] / ("%06d.png" % row["image_sources"][camera]["source_id"])
                os.link(source, raw / camera / ("%06d.png" % row["index"]))
        (raw / "frames.jsonl").write_text("".join(json.dumps(r)+"\n" for r in training),encoding="utf-8")
        (raw / "recording-status.json").write_text(json.dumps(dict(complete=True,frames=len(training))),encoding="utf-8")
        def encode_camera(camera, destination):
            selected = [r["image_sources"][camera]["source_id"] for r in aligned["rows"]]
            return encode_training(frame_paths[camera], frames[camera], selected, destination)
        output = export_trial(raw,list(CAMERAS),fps=30,robot_type="franka",task=task,metadata=metadata,
                              video_encoder=encode_camera if video_storage else None)
        data = output / "data/chunk-000/file-000.parquet"
        table = pq.read_table(data)
        table, ep, documents = physical_layout(output, root, streams, aligned, setup, calibration)
        episode = output / "meta/episodes/chunk-000/file-000.parquet"
        video_offsets = {}
        for camera in CAMERAS:
            continuous = work / camera; continuous.mkdir()
            raw_video = work / (camera+".mp4")
            if video_storage:
                names = list(dict.fromkeys(r['video_file'] for r in frames[camera]))
                # Safe segment names; copy/link into temporary folder for portable concat quoting.
                for i, name in enumerate(names):
                    os.link(source_path(frame_paths[camera], name), continuous / ('%06d.mp4' % i))
                listing = continuous / 'segments.txt'
                listing.write_text(''.join("file '%06d.mp4'\n" % i for i in range(len(names))), encoding='ascii')
                encode_timestamped_video(continuous,raw_video,[r['captured_ns']/1e9 for r in frames[camera]],
                                         input_video=listing.resolve())
            else:
                for record in frames[camera]:
                    name = "%06d.png" % record["frame_index"]
                    os.link(frame_paths[camera]/name,continuous/name)
                encode_timestamped_video(continuous,raw_video,[r["captured_ns"]/1e9 for r in frames[camera]])
            video = output / "videos" / ("observation.images."+camera) / "chunk-000/file-000.mp4"
            muxed = work / (camera+"-dual.mp4")
            subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-i",str(video),"-i",str(raw_video),
                "-map","0:v:0","-map","1:v:0","-c","copy","-movflags","+faststart",
                "-video_track_timescale","30000000",str(muxed)],check=True)
            muxed.replace(video)
            for index, count in [(0,len(training)),(1,len(frames[camera]))]:
                probe = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams",f"v:{index}","-count_frames","-show_entries","stream=nb_read_frames,avg_frame_rate","-of","json",str(video)]))
                from fractions import Fraction
                if index == 0 and Fraction(probe["streams"][0]["avg_frame_rate"]) != 30:
                    raise ValueError("Training video must be exactly30FPS")
                if int(probe["streams"][0]["nb_read_frames"]) != count: raise ValueError("Video frame count mismatch")
                timing = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams",f"v:{index}",
                    "-show_frames","-show_entries","frame=best_effort_timestamp_time","-of","json",str(video)]))
                actual_pts = [float(frame["best_effort_timestamp_time"]) for frame in timing["frames"]]
                expected_pts = ([i/30 for i in range(count)] if index == 0 else
                    [(record["captured_ns"]-frames[camera][0]["captured_ns"])/1e9 for record in frames[camera]])
                if len(actual_pts) != count or any(abs(a-b)>3e-6 for a,b in zip(actual_pts,expected_pts)):
                    raise ValueError("Video timestamps differ from selected source clock")
                subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(video),"-map",f"0:v:{index}","-f","null","-"],check=True)
            video_offsets[camera] = dict(training_origin_ns=aligned["start_ns"],continuous_origin_ns=frames[camera][0]["captured_ns"])
        marker = read(output / "meta/colosseum.json")
        marker.pop("capture_timestamp_semantics", None)
        marker.update(source_image_storage=STORAGE if video_storage else "png",
            format_version=FORMAT,package_format=PACKAGE_FORMAT,continuous_source_sha256=signature,source_hashes=source_hashes,
            timestamp_semantics="causal 30Hz grid on MiniPC monotonic clock",action_semantics=aligned["action_semantics"],
            quality=aligned["quality"],selected_items=list(EXPECTED_ITEMS),
            roboeval_layout=dict(version=2,model_resources_column="roboeval/model_resources",
                video_offsets=video_offsets,
                video_semantics="track0 aligned30FPS; track1 original continuous capture including initial wait"),
            limitations=dict(A5_full_range_accuracy="not_validated",B5_physical_classification="not_validated",
                C5_world_mounts_complete=calibration["world_extrinsics_complete"]))
        if video_storage:
            marker['source_video_files'] = sorted({
                source_path(frame_paths[c], r['video_file']).relative_to(root).as_posix()
                for c in CAMERAS for r in frames[c]})
        marker["action_space"] = streams["execution"][0]["action_space"]
        marker["training_layout"] = documents
        marker["delivery_profile"] = PACKAGE_FORMAT
        marker["training_auxiliary_columns"] = "omitted"
        marker["files"] = {p.relative_to(output).as_posix():sha(p) for p in output.rglob("*") if p.is_file() and p.name!="colosseum.json"}
        (output / "meta/colosseum.json").write_text(json.dumps(marker,indent=2),encoding="utf-8")
        if len([p for p in output.rglob("*") if p.is_file()]) != 9: raise ValueError("Expected nine-file layout")
        if not pq.read_table(data).equals(table) or not pq.read_table(episode).equals(ep): raise ValueError("Parquet readback mismatch")
        if any(sha(root/name) != digest for name,digest in source_hashes.items()): raise ValueError("Source changed during export")
        validate_export(output, metadata.get("run_id"))
        output.rename(destination)
    return destination


def validate_export(root, run_id):
    """Validate compact evidence before the unchanged upload transport is used."""
    import pyarrow.parquet as pq
    root = Path(root)
    marker = read(root / "meta/colosseum.json")
    source_video_manifest(marker)
    if marker.get("format_version") not in (FORMAT, LEGACY_FORMAT) or marker.get("run_id") != run_id:
        raise ValueError("Continuous dataset version/run mismatch")
    expected = set(marker["files"]) | {"meta/colosseum.json"}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != expected or len(actual) != 9: raise ValueError("Continuous dataset file set changed")
    for name, digest in marker["files"].items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or sha(path) != digest:
            raise ValueError("Continuous dataset checksum mismatch")
    episode = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet")
    if episode.num_rows != 1: raise ValueError("Expected one episode")
    if marker.get("package_format") == PACKAGE_FORMAT:
        return validate_physical(root, marker, episode)
    blobs = episode["roboeval/source_files"][0].as_py()
    source = {}
    for blob in blobs:
        if hashlib.sha256(blob["content"]).hexdigest() != blob["sha256"] or blob["sha256"] != marker["source_hashes"].get(blob["path"]):
            raise ValueError("Embedded source checksum mismatch")
        if blob["path"] in source: raise ValueError("Duplicate embedded source")
        source[blob["path"]] = blob["content"]
    setup = json.loads(source["setup.json"])
    arm = "arms/"+setup["arm_id"]+"/"
    def records(name): return [json.loads(line) for line in source[name].splitlines() if line.strip()]
    frames = {c: records(arm+"wrist.jsonl" if c == setup["wrist_camera"] else "shared/cameras/"+c+".jsonl") for c in CAMERAS}
    execution = records(arm+"execution.jsonl")
    status = json.loads(source["recording.json"])
    training_fps = 30 if marker.get("package_format") in ("franka-lerobot30-v1", "franka-lerobot30-raw100-v1") else 100
    result = align(fps=training_fps, states=records(arm+"state.jsonl"),frames=frames,executions=execution,
        commands=records(arm+"command.jsonl"),policies=records(arm+"policy.jsonl"),
        end_ns=status["end_ns"],action_space=execution[0]["action_space"],clock_id=json.loads(source["clock.json"])["clock_id"])
    table = pq.read_table(root / "data/chunk-000/file-000.parquet")
    stored = [json.loads(value) for value in table["roboeval/alignment"].to_pylist()]
    if stored != result["rows"]: raise ValueError("Stored alignment differs from source evidence")
    import numpy as np
    if not np.array_equal(np.asarray(table["action"].to_pylist(),dtype=np.float32),np.asarray([r["action"] for r in stored],dtype=np.float32)):
        raise ValueError("Training action differs from source target")
    # Independent per-row checks: do not rely only on re-running the aligner.
    successful = [e for e in execution if e.get("result") == "succeeded"]
    states = records(arm+"state.jsonl")
    start = successful[0]["completed_ns"]
    expected_count = ((status["end_ns"]-start+1)*training_fps-1)//1_000_000_000+1
    if table.num_rows != expected_count: raise ValueError("Incomplete training grid")
    timestamps = table["timestamp"].to_pylist()
    training_states = table["observation.state"].to_pylist()
    from bisect import bisect_right
    def source_index(records, field):
        ordered = sorted(records, key=lambda r: (r[field], r["source_id"]))
        return [r[field] for r in ordered], ordered
    def latest(index, stamp):
        ticks, ordered = index
        position = bisect_right(ticks, stamp)-1
        if position < 0:
            raise ValueError("No causal source for training row")
        return ordered[position]
    action_index = source_index(successful, "completed_ns")
    state_index = source_index(states, "received_ns")
    frame_indexes = {c: source_index(frames[c], "received_ns") for c in CAMERAS}
    for index, row in enumerate(stored):
        stamp = start+index*1_000_000_000//training_fps
        if row["grid_ns"] != stamp or abs(timestamps[index]-index/training_fps)>max(1e-6,abs(index/training_fps)*1e-7):
            raise ValueError("Training timestamp grid mismatch")
        last_action = latest(action_index, stamp)
        last_state = latest(state_index, stamp)
        if row["action_source_id"]!=last_action["source_id"] or row["state_source_id"]!=last_state["source_id"]:
            raise ValueError("Row did not select latest causal source")
        if not np.array_equal(np.asarray(training_states[index],dtype=np.float32),np.asarray(last_state["joint_position_rad"]+last_state["gripper_position"],dtype=np.float32)):
            raise ValueError("Training state differs from source")
        for camera in CAMERAS:
            last_frame=latest(frame_indexes[camera], stamp)
            if row["image_sources"][camera]["source_id"]!=last_frame["source_id"] or stamp-last_frame["captured_ns"]>IMAGE_MAX_AGE_NS:
                raise ValueError("Noncausal or stale image reference")
    if read(root / "meta/info.json")["fps"] != training_fps: raise ValueError("Wrong training frequency")
    return result


def package_assignment(a_run, b_run, destination):
    """Copy only the verified9 files per side into an atomic A/B delivery."""
    a_run,b_run,destination=map(Path,(a_run,b_run,destination))
    if destination.exists():raise ValueError("Delivery destination already exists")
    markers=[]
    for side,run in [("A",a_run),("B",b_run)]:
        marker=read(run/"lerobot/meta/colosseum.json")
        if marker.get("package_format")!=PACKAGE_FORMAT or marker.get("side")!=side:
            raise ValueError("Delivery side/format mismatch")
        validate_export(run/"lerobot",marker.get("run_id"))
        markers.append(marker)
    if (not markers[0].get("assignment_id") or markers[0]["assignment_id"]!=markers[1].get("assignment_id")
        or markers[0].get("task")!=markers[1].get("task") or markers[0].get("run_id")==markers[1].get("run_id")):
        raise ValueError("A/B do not identify two runs of the same assignment")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ab-delivery-",dir=destination.parent) as temporary:
        bundle=Path(temporary)/"task";bundle.mkdir()
        for side,run,marker in zip(("A","B"),(a_run,b_run),markers):
            for folder in ("lerobot",):
                shutil.copytree(run/folder,bundle/side/folder)
            validate_export(bundle/side/"lerobot",marker["run_id"])
        if len([p for p in bundle.rglob("*") if p.is_file()])!=18:
            raise ValueError("A/B delivery must contain exactly18 files")
        bundle.rename(destination)
    return destination


PHYSICAL_FIELDS = {
    "observation.joint_velocity": ("joint_velocity_rad_s", 7, "rad/s"),
    "observation.joint_torque": ("joint_torque_nm", 7, "N.m"),
    "observation.external_joint_torque": ("external_joint_torque_estimate_nm", 7, "N.m; filtered estimate"),
    "observation.eef_position": ("ee_position_m", 3, "m; recorded robot frame"),
    "observation.eef_orientation": ("ee_quaternion_wxyz", 4, "unit quaternion wxyz"),
    "observation.gripper_width": ("gripper_width_m", 1, "m"),
    "observation.gripper_reading": ("gripper_position", 1, "DROID normalized reading"),
    "observation.gripper_current": ("gripper_motor_current_a", 1, "A"),
}


def physical_layout(output, root, streams, aligned, setup, calibration):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .lerobot_export import _stats
    data = output / "data/chunk-000/file-000.parquet"
    episode = output / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(data)
    ep = pq.read_table(episode).to_pylist()[0]
    info = read(output / "meta/info.json")
    stats = read(output / "meta/stats.json")
    # Keep physical reference names and the standard 30Hz timestamp only.
    for name in ("observation.cartesian_position", "observation.capture_timestamp"):
        table = table.drop([name])
        info["features"].pop(name, None)
        stats.pop(name, None)
        ep = {k:v for k,v in ep.items() if not k.startswith("stats/" + name + "/")}
    states = {r["source_id"]:r for r in streams["state"]}
    commands = {r["source_id"]:r for r in streams["command"]}
    units = {}
    values = {}
    for name, (source, size, unit) in PHYSICAL_FIELDS.items():
        rows_ = [states[r["state_source_id"]][source] for r in aligned["rows"]]
        values[name] = np.asarray([v if isinstance(v,list) else [v] for v in rows_],dtype=np.float32)
        if values[name].shape != (table.num_rows,size) or not np.isfinite(values[name]).all():
            raise ValueError("Invalid physical field: " + name)
        units[name] = unit
    values["action.gripper_command"] = np.asarray([[commands[r["command_ids"][-1]]["command"][-1]] for r in aligned["rows"]],dtype=np.float32)
    units["action.gripper_command"] = "DROID submitted normalized position command"
    # No invented physical width conversion for the driver command.
    for name, array in values.items():
        table = table.append_column(name, pa.array(array.tolist(),type=pa.list_(pa.float32(),array.shape[1])))
        info["features"][name] = dict(dtype="float32",shape=[array.shape[1]],names=None)
        stats[name] = _stats(array)
        ep.update({f"stats/{name}/{k}":v for k,v in stats[name].items()})
    record_type = pa.list_(pa.struct([("kind",pa.string()),("source_id",pa.int64()),("evidence_json",pa.large_string())]))
    def records(groups):
        return [dict(kind=kind,source_id=r.get("source_id",i),evidence_json=json.dumps(r,sort_keys=True,allow_nan=False))
                for kind, rows_ in groups for i,r in enumerate(rows_)]
    actions = records([(n,streams[n]) for n in ("policy","command","execution")])
    shared = records([(n,rows(root / ("shared/"+n+".jsonl"))) for n in ("inference","operator")])
    outcome = read(root / "shared/outcome.json")
    ep["roboeval/score_0_100"] = outcome["score_0_100"]
    for name,value in outcome["labels"].items():
        ep["roboeval/"+name] = value if isinstance(value,(str,int,float,bool)) or value is None else json.dumps(value,sort_keys=True)
    ep = pa.Table.from_pylist([ep])
    ep = ep.append_column("roboeval/actions",pa.array([actions],type=record_type))
    ep = ep.append_column("roboeval/shared",pa.array([shared],type=record_type))
    resources = [dict(path=p.relative_to(root).as_posix(),sha256=sha(p),content=p.read_bytes()) for p in sorted(root.rglob("*"))
                 if p.is_file() and p.suffix not in (".json",".jsonl",".png",".mp4")]
    resource_type=pa.list_(pa.struct([("path",pa.string()),("sha256",pa.string()),("content",pa.large_binary())]))
    ep = ep.append_column("roboeval/model_resources",pa.array([resources],type=resource_type))
    documents = dict(setup=setup,clock=read(root/"clock.json"),outcome=outcome,camera_calibration=calibration,
        recording=read(root/"recording.json"),units=units,grid_start_ns=aligned["start_ns"],
        grid_end_ns=aligned["end_ns"],feedback_alignment="latest received feedback; no interpolation",
        action_semantics=aligned["action_semantics"],validation="raw sources checked before publication; raw state/frame streams excluded")
    documents["source_documents"]={p.relative_to(root).as_posix():read(p) for p in sorted(root.rglob("*.json"))}
    pq.write_table(table,data,compression="zstd")
    pq.write_table(ep,episode,compression="zstd")
    for name,obj in [("info",info),("stats",stats)]:
        (output/"meta"/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    return table,ep,documents


def validate_physical(root, marker, episode):
    import numpy as np
    import pyarrow.parquet as pq
    from bisect import bisect_right
    table=pq.read_table(root/"data/chunk-000/file-000.parquet")
    info=read(root/"meta/info.json")
    layout=marker["training_layout"]
    forbidden={"roboeval/alignment","roboeval/source_files","roboeval/states","roboeval/frames"}
    if forbidden.intersection(table.column_names+episode.column_names):raise ValueError("Raw archive in physical delivery")
    required=set(PHYSICAL_FIELDS)|{"observation.state","action","action.gripper_command"}
    if not required.issubset(table.column_names):raise ValueError("Missing physical columns")
    start,end=layout["grid_start_ns"],layout["grid_end_ns"]
    count=((end-start+1)*30-1)//1_000_000_000+1
    if info["fps"]!=30 or table.num_rows!=count or info["total_frames"]!=count:raise ValueError("Incomplete30Hz grid")
    from .lerobot_export import _stats
    stats=read(root/"meta/stats.json")
    expected_columns=required|{"timestamp","frame_index","episode_index","index","task_index"}
    if set(table.column_names)!=expected_columns:raise ValueError("Unexpected physical schema")
    from .franka_continuous import ACTION_DIMENSIONS
    action_size=ACTION_DIMENSIONS[marker["action_space"]] if "action_space" in marker else ACTION_DIMENSIONS[json.loads(episode["roboeval/actions"][0].as_py()[-1]["evidence_json"])["action_space"]]
    for name in required:
        a=np.asarray(table[name].to_pylist(),dtype=np.float32)
        size=PHYSICAL_FIELDS[name][1] if name in PHYSICAL_FIELDS else (8 if name=="observation.state" else 1 if name=="action.gripper_command" else action_size)
        if a.shape!=(count,size) or not np.isfinite(a).all() or info["features"][name]["shape"]!=[size]:raise ValueError("Invalid physical column")
        calculated=_stats(a)
        if stats[name]!=calculated:raise ValueError("Physical statistics mismatch")
        for key,value in calculated.items():
            if episode[f"stats/{name}/{key}"][0].as_py()!=value:raise ValueError("Episode statistics mismatch")
    if episode["length"][0].as_py()!=count:raise ValueError("Episode length mismatch")
    records=[(r["kind"],json.loads(r["evidence_json"])) for r in episode["roboeval/actions"][0].as_py()]
    groups={name:[r for kind,r in records if kind==name] for name in ("policy","command","execution")}
    successful=[e for e in groups["execution"] if e.get("result")=="succeeded"]
    ticks=[e["completed_ns"] for e in successful]
    if not ticks or ticks!=sorted(ticks) or ticks[0]!=start:raise ValueError("Invalid action timeline")
    policies={p["source_id"]:p for p in groups["policy"]}
    commands={c["source_id"]:c for c in groups["command"]}
    if len(policies)!=len(groups["policy"]) or len(commands)!=len(groups["command"]):raise ValueError("Duplicate evidence IDs")
    for e in successful:
        p=policies[e["policy_source_id"]]
        if not p.get("native_outputs") or not p.get("model_identity") or not e.get("sent") or p["received_ns"]>e["send_started_ns"]:
            raise ValueError("Missing/noncausal action evidence")
        if p["targets"][e["chunk_index"]]!=e["policy_action"]:raise ValueError("Policy target mismatch")
        for cid in e["command_ids"]:
            c=commands[cid]
            if c["execution_id"]!=e["source_id"] or c["result"]!="returned" or not e["send_started_ns"]<=c["send_started_ns"]<=c["returned_ns"]<=e["completed_ns"]<=end:
                raise ValueError("Invalid command receipt")
    for i in range(count):
        e=successful[bisect_right(ticks,start+i*1_000_000_000//30)-1]
        if not np.array_equal(np.asarray(table["action"][i].as_py(),dtype=np.float32),np.asarray(e["policy_action"],dtype=np.float32)):
            raise ValueError("Training action differs from successful target")
        expected=commands[e["command_ids"][-1]]["command"][-1]
        if table["action.gripper_command"][i].as_py()!=[float(np.float32(expected))]:raise ValueError("Gripper command mismatch")
        if abs(table["timestamp"][i].as_py()-i/30)>max(1e-6,i/30*1e-7):raise ValueError("Timestamp grid mismatch")
    shared=[(r["kind"],json.loads(r["evidence_json"])) for r in episode["roboeval/shared"][0].as_py()]
    if not {"inference","operator"}.issubset({k for k,r in shared}):raise ValueError("Missing shared evidence")
    for kind,r in shared:
        if r["clock_id"]!=layout["clock"]["clock_id"]:raise ValueError("Shared clock mismatch")
    for r in episode["roboeval/model_resources"][0].as_py():
        if hashlib.sha256(r["content"]).hexdigest()!=r["sha256"]:raise ValueError("Resource checksum mismatch")
    return dict(fps=30,start_ns=start,end_ns=end)


def validate_cleaned_source(output):
    """Allow retry only for a verified package with unchanged retained sources."""
    output = Path(output)
    marker_path = output / "meta/colosseum.json"
    marker = read(marker_path)
    receipt = read(output.parent / "png-cleanup.json")
    if receipt.get("marker_sha256") != sha(marker_path) or not (receipt.get("export_verified") or receipt.get("upload_confirmed")):
        raise ValueError("Cleanup receipt/package mismatch")
    validate_export(output, marker["run_id"])
    root = output.parent / "roboeval"
    videos = source_video_manifest(marker)
    for name, digest in marker["source_hashes"].items():
        p = source_file(root, name)
        if (p.suffix == ".png" or name in videos) and not p.exists():
            continue
        if not p.is_file() or sha(p) != digest:
            raise ValueError("Retained source changed: " + name)


def cleanup_uploaded_png(output):
    """Upload path: called only after the dataset /complete request succeeds."""
    return cleanup_verified_png(output, uploaded=True)


def cleanup_verified_png(output, *, uploaded=False):
    """Clean sources after verified export when uploads are deliberately skipped."""
    output = Path(output)
    marker_path = output / "meta/colosseum.json"
    if not marker_path.is_file():
        return
    marker = read(marker_path)
    if marker.get("package_format") != PACKAGE_FORMAT:
        return
    validate_export(output, marker["run_id"])
    run = output.parent.resolve()
    receipt_path = run / "png-cleanup.json"
    if receipt_path.exists():
        validate_cleaned_source(output)
    root = run / "roboeval"
    videos = source_video_manifest(marker)
    targets = []
    for name, digest in marker["source_hashes"].items():
        p = source_file(root, name)
        removable = p.suffix == ".png" or name in videos
        if removable and not p.exists() and receipt_path.exists():
            continue
        if not p.is_file() or sha(p) != digest:
            raise ValueError("Source changed before cleanup: " + name)
        if removable:
            targets.append(p)
    # Ordinary per-action snapshots duplicate this recording; not used by continuous export.
    for camera in CAMERAS:
        targets.extend((run / camera).glob("*.png"))
    for temporary_export in run.glob(".continuous-export-*"):
        if temporary_export.is_dir() and not temporary_export.is_symlink():
            targets.extend(temporary_export.rglob("*.png"))
    for p in targets:
        if p.is_symlink() or not p.resolve().is_relative_to(run):
            raise ValueError("Unsafe PNG cleanup path")
    receipt = dict(run_id=marker["run_id"],marker_sha256=sha(marker_path),export_verified=True,upload_confirmed=uploaded,
                   status="deleting",png_count=sum(p.suffix == ".png" for p in targets),
                   video_count=sum(p.suffix == ".mp4" for p in targets),bytes=sum(p.stat().st_size for p in targets))
    temporary = receipt_path.with_suffix(".tmp")
    with temporary.open("w",encoding="utf-8") as stream:
        json.dump(receipt,stream,indent=2);stream.flush();os.fsync(stream.fileno())
    temporary.replace(receipt_path)
    for p in targets:
        p.unlink()
    receipt["status"] = "complete"
    with temporary.open("w",encoding="utf-8") as stream:
        json.dump(receipt,stream,indent=2);stream.flush();os.fsync(stream.fileno())
    temporary.replace(receipt_path)
    validate_cleaned_source(output)
    print("Dataset verified; removed %d source image/video files (%d bytes)." % (len(targets),receipt["bytes"]),flush=True)
