import argparse
import os
from pathlib import Path
import subprocess
import sys

from .protocol import ARMS, SEEDS, training_config, write_json


ROOT = Path(__file__).resolve().parents[1]


def offline_environment():
    return {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "4")}


def execute(*args, env):
    command = [sys.executable, "-u", *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def check(prepared):
    env = {**offline_environment(), "CUDA_VISIBLE_DEVICES": ""}
    execute(ROOT / "test_contract.py", env=env)
    execute("-m", "unittest", "-v", "panoptic.test_protocol", env=env)
    if prepared is not None:
        from .integrity import load_prepared
        load_prepared(prepared, check_truth=True)
        print("Prepared holdout and paired-camera split verified on CPU")


def train(prepared, out, arm, base):
    env = offline_environment()
    os.environ.update({k: env[k] for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")})
    import torch
    from .evaluate import predict, score, verify_fit
    from .integrity import load_prepared, require
    from .planning import build_plan, replay_levels

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Panoptic training requires CUDA/BF16")
    for path in (base / "vae" / "config.json", base / "transformer" / "config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    split, datasets, queries = load_prepared(prepared)
    data = datasets[arm]
    out.mkdir(parents=True, exist_ok=False)
    plans = out / "plans"
    plans.mkdir()
    stage = "smoke"
    try:
        for stage in ("smoke", "fit"):
            print(f"STAGE {stage}", flush=True)
            cfg = training_config(stage)
            plan = build_plan(stage, arm, data, replay_levels(stage))
            plan_path = plans / f"{stage}.json"
            write_json(plan_path, plan)
            flags = ["--base", base, "--data", data, "--crossed-layout", "--rank", 16, "--lr", 1e-4,
                     "--head", "direct", "--camera-translation-scale", 2, "--stratify-probe-orders",
                     "--seed", cfg["seed"], "--size", cfg["size"], "--steps", cfg["steps"],
                     "--high-noise-mix", cfg["high_noise_mix"], "--rollout-order-mix", cfg["rollout_order_mix"],
                     "--camera-drop", cfg["camera_drop"], "--sample-seed", SEEDS[0],
                     "--endpoint-plan", plan_path, "--out", out / stage]
            if arm == "nearby":
                flags.append("--nearby-views")
            flags.extend(["--fixed", "--sample-steps", 2] if cfg["fixed"] else ["--probes", "--sample-steps", 16])
            execute(ROOT / "wan_atlas_demo.py", *flags, env=env)
            if stage == "smoke":
                execute(ROOT / "check_run.py", "smoke", out / "smoke", env=env)
        stage = "unseen"
        print(f"STAGE {stage}", flush=True)
        fit, predictions = out / "fit", out / "unseen"
        config = verify_fit(fit, plan, arm == "nearby")
        predictions.mkdir()
        predict(fit, config, queries, predictions)
        score(prepared, split, arm, predictions, data)
    except BaseException as error:
        write_json(out / "status.json", dict(stage=stage, complete=False, error=str(error)))
        raise
    write_json(out / "status.json", dict(stage="complete", complete=True, arm=arm))
    print("STAGE complete", flush=True)


def main():
    parser = argparse.ArgumentParser(prog="python -m panoptic", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Prepare synchronized Panoptic RGB frames on CPU")
    prep.add_argument("--scene-dir", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    offline = commands.add_parser("check", help="Run CPU-only contracts, with optional prepared-data checks")
    offline.add_argument("--prepared", type=Path)
    fit = commands.add_parser("run", help="Run GPU smoke, independent fit and three-seed evaluation")
    fit.add_argument("--arm", choices=tuple(ARMS), required=True)
    fit.add_argument("--prepared", type=Path, required=True)
    fit.add_argument("--base", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    paired = commands.add_parser("compare", help="Compare two completed arms on CPU")
    paired.add_argument("--holdout", type=Path, required=True)
    paired.add_argument("--nearby", type=Path, required=True)
    paired.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        from .prepare import prepare
        prepare(args.scene_dir.resolve(), args.out.resolve())
    elif args.command == "check":
        check(args.prepared)
    elif args.command == "run":
        train(args.prepared.resolve(), args.out.resolve(), args.arm, args.base.resolve())
    else:
        from .evaluate import compare
        compare(args.holdout, args.nearby, args.out)


if __name__ == "__main__":
    main()
