import numpy as np

from .protocol import ADDED, ARMS, CAMERAS, FRAMES, HELD_OUT, SCENE, SIZE, file_digest, read_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_path(directory, name, hashes):
    path = directory / name
    require(file_digest(path) == hashes[name], f"Prepared data changed: {path}")
    return path


def read_arrays(path):
    with np.load(path, allow_pickle=False) as handle:
        require(set(handle.files) == {"rgb", "K", "c2w", "seconds"}, f"Unexpected array layout: {path}")
        return dict(handle.items())


def load_prepared(prepared, check_truth=False):
    split = read_json(prepared / "split.json")
    require(split["scene"] == SCENE and tuple(split["frames"]) == FRAMES, "Unexpected scene or HD frames")
    require(tuple(split["original_cameras"]) == CAMERAS and tuple(split["context_cameras"]) == CAMERAS[:2]
            and split["held_out_camera"] == HELD_OUT and split["added_camera"] == ADDED, "Unexpected camera split")
    paths = {arm: verified_path(prepared / "train", name, split["training_sha256"]) for arm, name in ARMS.items()}
    original, expanded = (read_arrays(paths[arm]) for arm in ("holdout", "nearby"))
    for arrays, n in ((original, 8), (expanded, 10)):
        require(arrays["rgb"].shape == (n, SIZE, SIZE, 3) and arrays["rgb"].dtype == np.uint8, "Invalid training RGB")
        for key, shape in (("K", (n, 3, 3)), ("c2w", (n, 4, 4)), ("seconds", (n,))):
            require(arrays[key].shape == shape and np.isfinite(arrays[key]).all(), f"Invalid training {key}")
    for key in original:
        np.testing.assert_array_equal(expanded[key][:8], original[key])
    eval_dir, hashes = prepared / "evaluation", split["evaluation_sha256"]
    queries = {}
    for t, frame in enumerate(FRAMES):
        query = read_arrays(verified_path(eval_dir, f"query_{frame}.npz", hashes))
        require(query["rgb"].shape == (2, SIZE, SIZE, 3), "Inference must contain exactly two input images")
        require(query["K"].shape == (3, 3, 3) and query["c2w"].shape == (3, 4, 4)
                and query["seconds"].shape == (3,), "Invalid target metadata")
        for key in original:
            np.testing.assert_array_equal(query[key][:2], original[key][4*t:4*t+2])
        require(np.all(query["seconds"] == split["seconds"][t]), "Input and target must share the same timestamp")
        for key in ("K", "c2w"):
            require(np.isfinite(query[key]).all(), f"Invalid query {key}")
        positions = expanded["c2w"][:, :3, 3]
        require(np.all(np.linalg.norm(positions - query["c2w"][2, :3, 3], axis=1) > 1e-4),
                "Held-out camera pose appears in training")
        queries[frame] = query
        if check_truth:
            for kind in ("truth", "nearest"):
                verified_path(eval_dir, f"{kind}_{frame}.png", hashes)
    return split, paths, queries
