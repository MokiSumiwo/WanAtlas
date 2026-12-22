from collections import Counter
import hashlib
import random
from types import SimpleNamespace

import torch

from atlas_core import LATENT_CHANNELS, VAE_SPATIAL_STRIDE, sample_flow
from nearby_schedule import add_nearby_targets
from wan_atlas_demo import inputs, load_endpoint_plan, training_schedule
from .integrity import require
from .protocol import CANDIDATES, ROLLOUT, training_config


def replay_levels(stage):
    """Replay the training RNG on CUDA without loading the model or any images."""
    cfg = training_config(stage)
    torch.manual_seed(cfg["seed"])
    side = cfg["size"] // VAE_SPATIAL_STRIDE
    latent = torch.zeros((4, LATENT_CHANNELS, side, side), device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 1_000_003)
    levels = [sample_flow(latent, high_noise_mix=cfg["high_noise_mix"], high_noise_generator=rng)[1][-4:]
              for _ in range(cfg["steps"])]
    return torch.stack(levels).tolist()


def paired_endpoints(schedule, levels, cfg):
    flat = [t for row in levels for t in row]
    mask = [t == 1 for t in flat]
    if cfg["fixed"]:
        require(sum(mask) == 2 and mask[17] and not mask[16], "Smoke RNG differs from the validated CUDA stack")
        mask[17], mask[16] = False, True
        return [mask[i:i+4] for i in range(0, len(mask), 4)]
    require(sum(mask) == 378 and sum(mask[:1200]) == 110, "Fit RNG differs from the validated CUDA stack")
    targets = [target for order, _ in schedule for target in order]
    drop = [off for _, off in schedule for _ in range(4)]
    rng = random.Random(cfg["seed"] + 4_000_003)
    for start, stop in ((0, 300), (300, cfg["steps"])):
        slots = range(4*start, 4*stop)
        promote = []
        for target in (3, 6):
            pool = [i for i in slots if i % 4 == 2 and targets[i] == target]
            count = max(0, round(len(pool) * (12 / 50)) - sum(mask[i] for i in pool))
            eligible = [i for i in pool if .95 <= flat[i] < 1 and not drop[i]]
            promote.extend(rng.sample(eligible, count))
        donors = [[i for i in slots if targets[i] == target and mask[i]] for target in (0, 1)]
        first = round(len(promote) * len(donors[0]) / sum(map(len, donors)))
        demote = rng.sample(donors[0], first) + rng.sample(donors[1], len(promote) - first)
        for i in demote:
            mask[i] = False
        for i in promote:
            mask[i] = True
    require(sum(mask) == 378 and sum(mask[4*i+3] for i in range(300) if schedule[i][0] == list(ROLLOUT)) == 18,
            "Global or protected rollout endpoint count changed")
    return [mask[i:i+4] for i in range(0, len(mask), 4)]


def nearby_replacements(schedule, mask):
    replacements, used = [], set()
    for start, stop, endpoint_quota, other_quota in ((0, 300, 2, 16), (300, 1000, 4, 38)):
        for endpoint, quota in ((True, endpoint_quota), (False, other_quota)):
            pools = {(slot, time): [i for i in range(start, stop) if schedule[i][0] != list(ROLLOUT)
                                    and not schedule[i][1] and int(schedule[i][0][slot] >= 4) == time
                                    and mask[i][slot] == endpoint]
                     for slot in (2, 3) for time in (0, 1)}
            for slot, time in sorted(pools, key=lambda key: len(set(pools[key]) - used)):
                available = [i for i in pools[slot, time] if i not in used]
                require(len(available) >= quota, f"Insufficient nearby slots for {(start, slot, time, endpoint)}")
                for j in range(quota):
                    step = available[(2*j+1)*len(available)//(2*quota)]
                    used.add(step)
                    replacements.append([step, slot, 8+time])
    exposures = Counter((view, slot, mask[step][slot]) for step, slot, view in replacements)
    require(len(replacements) == 240 and all(exposures[view, slot, True] == 6 and exposures[view, slot, False] == 54
            for view in (8, 9) for slot in (2, 3)), "Unexpected nearby exposures")
    return sorted(replacements)


def build_plan(stage, arm, data_path, levels):
    config = training_config(stage)
    nearby = arm == "nearby"
    args = SimpleNamespace(**config, data=data_path, crossed_layout=True, nearby_views=nearby)
    boundary = None if args.fixed else 300
    schedule = training_schedule(list(ROLLOUT), list(CANDIDATES), args, stratify_after=boundary)
    require(len(levels) == args.steps and all(len(row) == 4 for row in levels), "Invalid timestep replay")
    mask = paired_endpoints(schedule, levels, config)
    replacements = []
    if nearby and args.fixed:
        schedule = training_schedule([0, 1, 8, 9], list(CANDIDATES), args)
    elif nearby:
        replacements = nearby_replacements(schedule, mask)
        schedule = add_nearby_targets(schedule, replacements)
    digest = hashlib.sha256()
    for tensor in inputs(args, device="cpu"):
        digest.update(tensor.contiguous().numpy().tobytes())
    plan = dict(config=config, data_sha256=digest.hexdigest(), stratify_after=boundary,
                orders=[order for order, _ in schedule], camera_off=[off for _, off in schedule],
                baseline_t=levels, endpoint_mask=mask)
    if replacements:
        plan["nearby_replacements"] = replacements
    load_endpoint_plan(plan, args, plan["data_sha256"], schedule, "cpu")
    return plan
