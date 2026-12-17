"""Acceptance gates for remote runs. Standard library only, no GPU needed.

    python check_run.py smoke runs/smoke/smoke
    python check_run.py fit runs/fit
    python check_run.py ablation runs/no_camera --reference runs/fit

Exit code 0 means every gate passed. Thresholds equal those enforced during
training (leak_check) and in evaluate_controls.py. They are never relaxed here.
Ablation effects are reported, not judged: only protocol equality is a gate.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

FORBIDDEN_MAX = 1e-4
PREFIX_TOL = 0.08
HISTORY_MIN = 1e-7
SAMPLE_SEEDS = (773, 774, 775)
SAME_PROTOCOL = ("base", "revision", "seed", "head", "holdout", "size", "rank", "lr",
                 "camera_drop", "sample_steps", "fixed")


class Gates:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=""):
        self.rows.append({"gate": name, "pass": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (f" : {detail}" if detail != "" else ""))

    @property
    def ok(self):
        return all(r["pass"] for r in self.rows)


def load_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def check_loss(run, config, gates):
    path = run / "loss.csv"
    if not path.is_file():
        gates.add(f"{run.name}: loss.csv exists", False)
        return None
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    gates.add(f"{run.name}: loss.csv has one row per step", len(rows) == config["steps"],
              f"{len(rows)} rows, steps={config['steps']}")
    cols = ("loss", "loss_1", "loss_2", "loss_3", "loss_4", "grad_norm")
    finite = all(number(r[c]) is not None and math.isfinite(number(r[c])) for r in rows for c in cols)
    gates.add(f"{run.name}: loss and grad_norm finite", finite)
    first = rows[:5]
    for col, label in (("head_grad", "xhead"), ("up_grad", "LoRA up"), ("down_grad", "LoRA down")):
        if config["head"] == "velocity" and col == "head_grad":
            continue
        vals = [number(r[col]) for r in first if number(r[col]) is not None]
        gates.add(f"{run.name}: {label} gradient nonzero within first 5 steps",
                  any(v > 0 for v in vals), f"max={max(vals) if vals else None}")
    losses = [number(r["loss"]) for r in rows]
    k = min(20, max(1, len(losses) // 2))
    return {"mean_first": sum(losses[:k]) / k, "mean_last": sum(losses[-k:]) / k}


def check_causality(run, gates):
    rows = load_json(run / "causality.json")
    if rows is None:
        gates.add(f"{run.name}: causality.json exists", False)
        return
    gates.add(f"{run.name}: four noisy queries audited", len(rows) == 4, f"{len(rows)} rows")
    gates.add(f"{run.name}: forbidden blocks isolated (<= {FORBIDDEN_MAX})",
              all(r["forbidden_max"] <= FORBIDDEN_MAX for r in rows),
              max(r["forbidden_max"] for r in rows))
    gates.add(f"{run.name}: legal-prefix equivalence (<= {PREFIX_TOL})",
              all(r["normalized_rmse"] <= PREFIX_TOL for r in rows),
              max(r["normalized_rmse"] for r in rows))
    gates.add(f"{run.name}: allowed history changes output",
              any(r["allowed_history_rms"] > HISTORY_MIN for r in rows),
              max(r["allowed_history_rms"] for r in rows))


def check_files(run, config, gates):
    names = ["config.json", "manifest.json", "metrics.json", "truth_vs_generated.png"]
    if config["steps"] > 0:
        names.append("adapter.pt")
    missing = [n for n in names if not (run / n).is_file()]
    gates.add(f"{run.name}: required files present", not missing, missing or "")
    metrics = load_json(run / "metrics.json") or {}
    psnr_ok = bool(metrics) and all(math.isfinite(v["psnr"]) for v in metrics.values())
    keys = [k for k in metrics if k.startswith("rollout_")]
    gates.add(f"{run.name}: metrics finite, rollout present", psnr_ok and len(keys) == 2, keys)
    return metrics


def check_run(run, gates):
    config = load_json(run / "config.json")
    if config is None:
        gates.add(f"{run.name}: config.json exists", False)
        return None, None
    metrics = check_files(run, config, gates)
    check_causality(run, gates)
    trend = check_loss(run, config, gates) if config["steps"] > 0 else None
    return config, dict(metrics=metrics, loss_trend=trend)


def smoke(args):
    gates = Gates()
    run = Path(args.run)
    config, info = check_run(run, gates)
    if config is not None:
        gates.add("smoke protocol: fixed targets, 5 steps, no camera dropout",
                  config["fixed"] and config["steps"] == 5 and config["camera_drop"] == 0,
                  dict(steps=config["steps"], size=config["size"]))
    return gates, info


def scored(run):
    s = load_json(run / "control_scores.json") or {}
    d1 = s.get("D1", {})
    def pick(k, f):
        return d1.get(k, {}).get(f)
    return dict(sample_seed=s.get("sample_seed"), camera=s.get("camera", {}).get("pass"),
                time=s.get("time", {}).get("pass"), d1_center=s.get("D1_center_pass"),
                joint=s.get("joint_pass"),
                vae_psnr=pick("vae_7", "full_psnr"),
                rollout_psnr=pick("rollout_2_view7", "full_psnr"),
                rollout_motion_psnr=pick("rollout_2_view7", "motion_roi_psnr"),
                teacher_psnr=pick("teacher_2_view7", "full_psnr"),
                wrong_psnr=pick("wrong_history_2_view7", "full_psnr"),
                no_previous_psnr=pick("no_previous_1_view7", "full_psnr"))


def arm(args, gates):
    root = Path(args.run)
    summary = load_json(root / "summary.json")
    gates.add(f"{root.name}: summary.json exists", summary is not None)
    if summary is None:
        return None
    seeds = tuple(summary["sample_seeds"])
    gates.add(f"{root.name}: three sampling seeds", seeds == SAMPLE_SEEDS, seeds)
    report = {"summary": summary, "samples": [], "base": None}
    for name in summary["runs"]:
        run = root / name
        config, info = check_run(run, gates)
        gates.add(f"{name}: control_scores.json exists", (run / "control_scores.json").is_file())
        if config is not None and config["sample_seed"] == SAMPLE_SEEDS[0]:
            report["base"] = config
            report["loss_trend"] = info["loss_trend"]
        report["samples"].append(scored(run))
    return report


def fit(args):
    gates = Gates()
    report = arm(args, gates)
    if report is not None:
        passes = sum(1 for s in report["samples"] if s["joint"])
        gates.add("joint controls: camera + time + D1 centroid in >= 2 of 3 seeds", passes >= 2,
                  f"{passes}/3")
        gates.add("sampling seeds reload the same adapter (steps=0 in re-runs)",
                  all(load_json(Path(args.run) / n / "config.json")["steps"] == 0
                      for n in report["summary"]["runs"][1:]))
    return gates, report


def ablation(args):
    gates = Gates()
    report = arm(args, gates)
    if report is None or report["base"] is None:
        return gates, report
    ref = arm(argparse.Namespace(run=args.reference), Gates())
    cfg, ref_cfg = report["base"], ref["base"] if ref else None
    if ref_cfg is None:
        gates.add("reference fit arm readable", False)
        return gates, report
    same = {k: (cfg.get(k) == ref_cfg.get(k)) for k in SAME_PROTOCOL + ("steps",)}
    gates.add("protocol identical to fit except the ablated flag", all(same.values()),
              [k for k, v in same.items() if not v] or "")
    flags = (bool(cfg["train_no_camera"]), bool(cfg["train_no_time"]))
    gates.add("exactly one ablation flag set", sum(flags) == 1 and not (ref_cfg["train_no_camera"]
              or ref_cfg["train_no_time"]), flags)
    man = load_json(Path(args.run) / report["summary"]["runs"][0] / "manifest.json") or {}
    rman = load_json(Path(args.reference) / ref["summary"]["runs"][0] / "manifest.json") or {}
    gates.add("same input data hash", man.get("data_sha256") == rman.get("data_sha256") is not None)
    gates.add("same base weights", man.get("base") == rman.get("base")
              and man.get("revision") == rman.get("revision"))
    report["reference_samples"] = ref["samples"]
    report["note"] = "Effect sizes are reported as measured. They are not pass/fail gates."
    return gates, report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("smoke", "fit", "ablation"))
    p.add_argument("run", help="smoke run directory, or experiment-arm directory containing summary.json")
    p.add_argument("--reference", help="fit arm directory (ablation mode)")
    args = p.parse_args()
    if args.mode == "ablation" and not args.reference:
        p.error("ablation needs --reference runs/fit")
    gates, report = {"smoke": smoke, "fit": fit, "ablation": ablation}[args.mode](args)
    out = Path(args.run) / "acceptance.json"
    out.write_text(json.dumps({"mode": args.mode, "all_passed": gates.ok, "gates": gates.rows,
                               "report": report}, indent=2, default=str), encoding="utf-8")
    print(f"{'ALL GATES PASSED' if gates.ok else 'SOME GATES FAILED'} -> {out}")
    sys.exit(0 if gates.ok else 1)


if __name__ == "__main__":
    main()
