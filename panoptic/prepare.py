import json
from pathlib import Path
import tarfile
import tempfile

import cv2
import numpy as np
from PIL import Image

from .protocol import ADDED, ARMS, CAMERAS, CROP_SIDE, FPS, FRAMES, HELD_OUT, SCENE, SIZE
from .protocol import file_digest, read_json, write_json


def actor_landmarks(archive_path):
    with tarfile.open(archive_path) as archive:
        frames = {}
        for member in archive.getmembers():
            stem = member.name.rsplit("/", 1)[-1].removesuffix(".json")
            number = stem.removeprefix("body3DScene_")
            if not (member.isfile() and number != stem and number.isdigit() and int(number) in FRAMES):
                continue
            frame = int(number)
            if frame in frames:
                raise ValueError(f"Duplicate HD annotation frame {frame}")
            with archive.extractfile(member) as handle:
                frames[frame] = {b["id"]: np.asarray(b["joints19"]).reshape(-1, 4)
                                 for b in json.load(handle)["bodies"]}
    start, end = (frames[i] for i in FRAMES)
    matches = []
    for actor in start.keys() & end.keys():
        a, b = start[actor], end[actor]
        good = (a[:, 3] > .3) & (b[:, 3] > .3)
        good &= np.isin(np.arange(19), (0, 1, 2, 3, 4, 5, 9, 10, 11, 15, 16, 17, 18))
        if np.count_nonzero(good) >= 7:
            matches.append((a[good, :3], b[good, :3]))
    if len(matches) < 2:
        raise ValueError("Missing matched HD actor landmarks")
    stage = np.concatenate([first for first, _ in matches]).mean(0)
    return np.concatenate(min(matches, key=lambda pair: np.linalg.norm(pair[0].mean(0) - stage)))


def rectify_camera(row, points, center):
    width, height = row["resolution"]
    resolution = (width, height)
    k, rotation = [np.array(row[key], dtype=np.float64) for key in ("K", "R")]
    translation = np.asarray(row["t"], dtype=np.float64).reshape(3)
    distortion = np.asarray(row["distCoef"], dtype=np.float64)
    rectified, _ = cv2.getOptimalNewCameraMatrix(k, distortion, resolution, 0, resolution)
    xyz = (rotation @ points.T).T + translation
    if np.any(xyz[:, 2] <= 0):
        raise ValueError(f"Actor falls behind camera {row['name']}")
    pixels = (rectified @ xyz.T).T / xyz[:, 2, None]
    low, high = pixels[:, :2].min(0), pixels[:, :2].max(0)
    origin = np.rint((low + high) / 2 - CROP_SIDE / 2).astype(int)
    origin = np.clip(origin, 0, [width - CROP_SIDE, height - CROP_SIDE])
    if min(np.min(low - origin), np.min(origin + CROP_SIDE - high)) < 40:
        raise ValueError(f"Actor does not fit the validated crop for {row['name']}")
    camera_center = -rotation.T @ translation - center
    pose = np.eye(4)
    pose[:3, :3] = rotation.T
    pose[:3, 3] = camera_center / 100
    k_crop = rectified.copy()
    k_crop[:2, 2] += .5 - origin
    k_crop[:2] *= SIZE / CROP_SIDE
    return k, distortion, rectified, resolution, origin, k_crop, pose


def camera_frames(scene_dir, row, points, center):
    k, distortion, rectified, resolution, origin, k_crop, pose = rectify_camera(row, points, center)
    path = scene_dir / "hdVideos" / f"hd_{row['name']}.mp4"
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > .05:
            raise ValueError(f"Cannot decode {path} at the expected HD rate")
        mx, my = cv2.initUndistortRectifyMap(k, distortion, None, rectified, resolution, cv2.CV_32FC1)
        left, top = origin
        images = []
        for frame in FRAMES:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                raise ValueError(f"Cannot seek to HD frame {frame} in {path}")
            ok, image = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise ValueError(f"Cannot decode exact HD frame {frame} in {path}")
            rect = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
            crop = rect[top:top + CROP_SIDE, left:left + CROP_SIDE]
            images.append(cv2.cvtColor(cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return np.stack(images), k_crop.astype(np.float32), pose.astype(np.float32), origin.tolist()


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def prepare_into(scene_dir, out):
    cv2.setNumThreads(2)
    points = actor_landmarks(scene_dir / "hdPose3d_stage1_coco19.tar")
    center = points.mean(0)
    calibration = read_json(scene_dir / f"calibration_{SCENE}.json")
    rows = {row["name"]: row for row in calibration["cameras"] if row["type"] == "hd"}
    observed = {camera: camera_frames(scene_dir, rows[camera], points, center) for camera in (*CAMERAS, ADDED)}
    truth_rgb, target_k, target_pose, target_crop = camera_frames(scene_dir, rows[HELD_OUT], points, center)
    seconds = [(frame - FRAMES[0]) / FPS for frame in FRAMES]
    train_dir, eval_dir = out / "train", out / "evaluation"
    train_dir.mkdir()
    eval_dir.mkdir()
    original = None
    hashes = {}
    for arm, name in ARMS.items():
        layout = [(camera, t) for t in range(2) for camera in CAMERAS]
        if arm == "nearby":
            layout.extend((ADDED, t) for t in range(2))
        arrays = dict(rgb=np.stack([observed[c][0][t] for c, t in layout]),
                      K=np.stack([observed[c][1] for c, _ in layout]),
                      c2w=np.stack([observed[c][2] for c, _ in layout]),
                      seconds=np.array([seconds[t] for _, t in layout], dtype=np.float64))
        path = train_dir / name
        np.savez_compressed(path, **arrays)
        hashes[name] = file_digest(path)
        if arm == "holdout":
            original = arrays
    nearest = CAMERAS[-1]
    old_angle = angle(target_pose[:3, 3], observed[nearest][2][:3, 3])
    new_angle = angle(target_pose[:3, 3], observed[ADDED][2][:3, 3])
    separation = angle(observed[nearest][2][:3, 3], observed[ADDED][2][:3, 3])
    if not new_angle < old_angle < separation:
        raise ValueError("Camera spacing differs from the validated split")
    eval_hashes = {}
    for t, frame in enumerate(FRAMES):
        refs = slice(4*t, 4*t + 2)
        query = eval_dir / f"query_{frame}.npz"
        np.savez_compressed(query, rgb=original["rgb"][refs], K=np.concatenate((original["K"][refs], target_k[None])),
                            c2w=np.concatenate((original["c2w"][refs], target_pose[None])),
                            seconds=np.full(3, seconds[t], dtype=np.float64))
        truth = eval_dir / f"truth_{frame}.png"
        image = eval_dir / f"nearest_{frame}.png"
        Image.fromarray(truth_rgb[t]).save(truth)
        Image.fromarray(observed[nearest][0][t]).save(image)
        eval_hashes.update({path.name: file_digest(path) for path in (query, truth, image)})
    write_json(out / "split.json", dict(scene=SCENE, frames=FRAMES, seconds=seconds, fps=FPS,
               original_cameras=CAMERAS, context_cameras=CAMERAS[:2], held_out_camera=HELD_OUT,
               added_camera=ADDED, nearest_original_camera=nearest, original_distance_deg=old_angle,
               added_distance_deg=new_angle, outer_angle_deg=separation, target_crop=target_crop,
               crops={name: values[3] for name, values in observed.items()}, world_center_cm=center.tolist(),
               training_sha256=hashes, evaluation_sha256=eval_hashes))


def prepare(scene_dir, out):
    if out.exists():
        raise FileExistsError(f"Prepared directory already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".panoptic-", dir=out.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        prepare_into(scene_dir, staging)
        from .integrity import load_prepared
        load_prepared(staging, check_truth=True)
        staging.rename(out)
    print(f"Prepared {SCENE}: {out}")
