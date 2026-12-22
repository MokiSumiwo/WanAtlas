from pathlib import Path
import tempfile
import unittest

import numpy as np

from wan_atlas_demo import fixture
from .integrity import load_prepared
from .planning import build_plan
from .protocol import ADDED, ARMS, CAMERAS, FRAMES, HELD_OUT, SCENE, file_digest, read_json, write_json


class PanopticProtocol(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        train = self.root / "train"
        train.mkdir()
        self.evaluation = self.root / "evaluation"
        self.evaluation.mkdir()
        images, intrinsics, poses, seconds = fixture(256)
        original = dict(rgb=images, K=intrinsics, c2w=poses, seconds=seconds)
        extra = {k: v[[2, 6]].copy() for k, v in original.items()}
        extra["c2w"][:, 0, 3] = .33
        hashes = {}
        for arm, name in ARMS.items():
            arrays = {k: np.concatenate((v, extra[k])) for k, v in original.items()} if arm == "nearby" else original
            path = train / name
            np.savez_compressed(path, **arrays)
            hashes[name] = file_digest(path)
        query_hashes = {}
        for i, frame in enumerate(FRAMES):
            ids = [4*i, 4*i+1, 4*i+2]
            query = {key: v[ids].copy() for key, v in original.items()}
            query["rgb"] = query["rgb"][:2]
            query["c2w"][2, 0, 3] = .09
            path = self.evaluation / f"query_{frame}.npz"
            np.savez_compressed(path, **query)
            query_hashes[path.name] = file_digest(path)
        self.split_path = self.root / "split.json"
        write_json(self.split_path, dict(scene=SCENE, frames=FRAMES, seconds=[0., 1.5],
                   original_cameras=CAMERAS, context_cameras=CAMERAS[:2], held_out_camera=HELD_OUT,
                   added_camera=ADDED, training_sha256=hashes, evaluation_sha256=query_hashes))

    def test_training_expansion_and_two_image_queries(self):
        _, paths, queries = load_prepared(self.root)
        self.assertEqual(set(paths), {"holdout", "nearby"})
        self.assertEqual(list(queries), list(FRAMES))
        self.assertTrue(all(len(query["rgb"]) == 2 for query in queries.values()))

    def test_reject_target_pose_from_training_even_with_updated_checksum(self):
        path = self.evaluation / f"query_{FRAMES[0]}.npz"
        with np.load(path) as query:
            arrays = dict(query.items())
        arrays["c2w"][2] = arrays["c2w"][0]
        np.savez_compressed(path, **arrays)
        split = read_json(self.split_path)
        split["evaluation_sha256"][path.name] = file_digest(path)
        write_json(self.split_path, split)
        with self.assertRaisesRegex(ValueError, "Held-out camera pose"):
            load_prepared(self.root)

    def test_paired_smoke_plan_with_no_gpu(self):
        _, paths, _ = load_prepared(self.root)
        levels = [[.5] * 4 for _ in range(5)]
        levels[1][3] = levels[4][1] = 1.
        old = build_plan("smoke", "holdout", paths["holdout"], levels)
        new = build_plan("smoke", "nearby", paths["nearby"], levels)
        self.assertEqual(old["endpoint_mask"], new["endpoint_mask"])
        self.assertEqual(old["orders"], [[0, 1, 2, 7]] * 5)
        self.assertEqual(new["orders"], [[0, 1, 8, 9]] * 5)
        self.assertTrue(new["endpoint_mask"][4][0])
        self.assertFalse(new["endpoint_mask"][4][1])
