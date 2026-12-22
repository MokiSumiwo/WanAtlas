from collections import Counter
import csv
import math
from types import SimpleNamespace

import numpy as np
from PIL import Image

from check_run import Gates, check_run
from .integrity import read_arrays, require, verified_path
from .protocol import ADDED, CAMERAS, FRAMES, SEEDS, SIZE, read_json, write_json


def verify_fit(fit, plan, nearby):
    gates = Gates()
    config, _ = check_run(fit, gates)
    require(gates.ok, "Fit failed structural checks")
    require(config["load"] is None and config["head"] == "direct" and config.get("nearby_views", False) == nearby,
            "Fit must start from the base model with the specified RGB arm")
    with (fit / "loss.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    require([int(row["step"]) for row in rows] == list(range(1, 1001)), "Incomplete fit")
    with (fit / "noise_stats.csv").open(newline="") as handle:
        noise = list(csv.DictReader(handle))
    require(len(noise) == 4000, "Expected four supervised views at every fit step")
    counts = Counter()
    for i, row in enumerate(noise):
        step, slot = divmod(i, 4)
        view, endpoint = int(row["target_view"]), float(row["t"]) == 1
        require(int(row["step"]) == step+1 and int(row["query_order"]) == slot+1
                and view == plan["orders"][step][slot] and endpoint == plan["endpoint_mask"][step][slot]
                and bool(int(row["camera_off"])) == plan["camera_off"][step], f"Training diverged from plan at row {i+1}")
        counts[view, endpoint] += 1
    require(sum(n for (_, endpoint), n in counts.items() if endpoint) == 378, "Endpoint count changed")
    if nearby:
        require(all(counts[v, True] == 12 and counts[v, False] == 108 for v in (8, 9)),
                "Added-camera exposure changed")
    return config


def predict(fit, config, queries, output):
    import torch
    from wan_atlas_demo import OverfitModel, codec, decode_view, encode_views, generate, save_image, scale_camera_translations

    args = SimpleNamespace(**config)
    pack = codec(args.base, args.revision)
    model = OverfitModel(args).cuda().eval()
    params = {key: p for key, p in model.named_parameters() if p.requires_grad}
    state = torch.load(fit / "adapter.pt", map_location="cpu", weights_only=True)
    require(params.keys() == state.keys(), "Adapter keys differ from trained model")
    with torch.no_grad():
        for key, parameter in params.items():
            parameter.copy_(state[key])
        del state
        for frame, query in queries.items():
            rgb = torch.from_numpy(query["rgb"]).permute(0, 3, 1, 2).float() / 127.5 - 1
            geometry = tuple(torch.as_tensor(query[k], device="cuda") for k in ("K", "c2w", "seconds"))
            data = scale_camera_translations((rgb, *geometry), args.camera_translation_scale)
            latents = encode_views(rgb, pack)
            require(latents.shape[0] == 2 and torch.isfinite(latents).all(), "Invalid reference latents")
            for seed in SEEDS:
                args.sample_seed = seed
                (prediction,) = generate(model, data, latents, args, [0, 1, 2])
                require(torch.isfinite(prediction).all(), f"Nonfinite prediction for {frame}/{seed}")
                save_image(decode_view(prediction, pack), output / f"gen_{frame}_{seed}.png")
                print(f"Generated frame {frame}, seed {seed}", flush=True)


def rgb(path):
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    require(array.shape == (SIZE, SIZE, 3), f"Unexpected image size: {path}")
    return array


def psnr(a, b, region=None):
    error = (a - b) ** 2
    return -10 * math.log10(max(1e-12, float(np.mean(error if region is None else error[region]))))


def score(prepared, split, arm, output, data_path):
    eval_dir, hashes = prepared / "evaluation", split["evaluation_sha256"]
    known = (*CAMERAS, ADDED) if arm == "nearby" else CAMERAS
    training = read_arrays(data_path)["rgb"]
    rows = []
    for t, frame in enumerate(FRAMES):
        truth = rgb(verified_path(eval_dir, f"truth_{frame}.png", hashes))
        nearest = rgb(verified_path(eval_dir, f"nearest_{frame}.png", hashes))
        change = np.mean(np.abs(truth - nearest), axis=-1)
        region = change >= max(.035, float(np.quantile(change, .8)))
        require(region.any(), "Degenerate view-difference region")
        reference_psnr, reference_region = psnr(nearest, truth), psnr(nearest, truth, region)
        ids = [4*t+i for i in range(4)] + ([8+t] if arm == "nearby" else [])
        candidates = {camera: training[i] / 255 for camera, i in zip(known, ids, strict=True)}
        for seed in SEEDS:
            generated = rgb(output / f"gen_{frame}_{seed}.png")
            similarity = {name: psnr(generated, image) for name, image in candidates.items()}
            result = dict(frame=frame, seed=seed, full_psnr=psnr(generated, truth),
                          contrast_psnr=psnr(generated, truth, region), nearest_full_psnr=reference_psnr,
                          nearest_contrast_psnr=reference_region, most_similar_seen=max(similarity, key=similarity.get),
                          seen_psnr=similarity)
            if arm == "nearby":
                result["copy_added_psnr"] = psnr(candidates[ADDED], truth)
            rows.append(result)
    write_json(output / "scores.json", dict(arm=arm, split=split, seeds=SEEDS, results=rows))


def compare(holdout, nearby, output):
    before, after = (read_json(arm / "unseen" / "scores.json") for arm in (holdout, nearby))
    require(before["arm"] == "holdout" and after["arm"] == "nearby" and before["split"] == after["split"],
            "Results must use the same prepared split")
    base_config, new_config = (read_json(arm / "fit" / "config.json") for arm in (holdout, nearby))
    ignored = {"data", "out", "endpoint_plan", "nearby_views"}
    require({k: v for k, v in base_config.items() if k not in ignored} ==
            {k: v for k, v in new_config.items() if k not in ignored}, "Training settings are unpaired")
    old_plan, new_plan = (read_json(arm / "plans" / "fit.json") for arm in (holdout, nearby))
    for key in ("baseline_t", "endpoint_mask", "camera_off"):
        require(old_plan[key] == new_plan[key], f"Unpaired fit {key}")
    rows = []
    for old, new in zip(before["results"], after["results"], strict=True):
        require((old["frame"], old["seed"]) == (new["frame"], new["seed"]), "Unpaired frames or seeds")
        rows.append(dict(frame=old["frame"], seed=old["seed"], holdout=old, nearby=new,
                         gain=new["full_psnr"]-old["full_psnr"], contrast_gain=new["contrast_psnr"]-old["contrast_psnr"]))
    require([(r["frame"], r["seed"]) for r in rows] == [(f, s) for f in FRAMES for s in SEEDS], "Incomplete results")
    improved = [seed for seed in SEEDS if all(r["gain"] > 0 and r["contrast_gain"] > 0
                                              for r in rows if r["seed"] == seed)]
    write_json(output, dict(split=before["split"], rows=rows, seeds_improved_on_both_frames=improved))
    print(f"Paired comparison written to {output}")
