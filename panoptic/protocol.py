import hashlib
import json


SCENE = "160906_band1"
FRAMES = (400, 445)
FPS = 30000 / 1001
CAMERAS = ("00_02", "00_22", "00_07", "00_12")
HELD_OUT = "00_05"
ADDED = "00_26"
SEEDS = (773, 774, 775)
SIZE = 256
CROP_SIDE = 992
ROLLOUT = (0, 1, 2, 7)
CANDIDATES = (2, 3, 6, 7)
ARMS = {"holdout": "panoptic_crossed8.npz", "nearby": "panoptic_nearby10.npz"}


def training_config(stage):
    fixed = stage == "smoke"
    return dict(seed=42, size=128 if fixed else SIZE, steps=5 if fixed else 1000,
                fixed=fixed, high_noise_mix=.25, rollout_order_mix=.6,
                stratify_probe_orders=True, camera_drop=0. if fixed else .1)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
