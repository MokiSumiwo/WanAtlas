"""Launch one small controlled arm in a new directory. Run from extracted project."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

root = Path(__file__).resolve().parent


def run(*args):
    argv = [sys.executable, "-u", *map(str,args)]
    print(">",subprocess.list2cmdline(argv), flush=True)
    subprocess.run(argv, cwd=root, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["check","smoke","fit","holdout","velocity","no_time","no_camera"])
    p.add_argument("--out",type=Path)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--size",type=int,help="Square image size. Defaults to 128 for smoke and 256 otherwise.")
    p.add_argument("--samples",type=int,choices=(1,3),default=1)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--base",help="Hugging Face repo ID or local Wan2.2-TI2V-5B Diffusers directory.")
    p.add_argument("--revision",help="Hugging Face revision for a remote model.")
    a = p.parse_args()
    if a.arm == "check":
        run("test_contract.py")
        return
    if a.steps <= 0:
        p.error("Training steps must be positive")
    out = (a.out or Path("runs") / a.arm).resolve()
    out.mkdir(parents=True,exist_ok=False)
    modes = {"fit":[],"smoke":["--fixed","--camera-drop","0","--sample-steps","2"],
             "velocity":["--head","velocity"],"holdout":["--holdout"],
             "no_camera":["--train-no-camera"],"no_time":["--train-no-time"]}
    common = ["wan_atlas_demo.py","--seed",a.seed,*modes[a.arm]]
    if a.base is not None:
        base = str(Path(a.base).resolve()) if Path(a.base).is_dir() else a.base
        common.extend(["--base",base])
    if a.revision is not None:
        common.extend(["--revision",a.revision])
    if a.size is not None:
        common.extend(["--size",a.size])
    elif a.arm == "smoke":
        common.extend(["--size",128])
    if a.arm=="smoke":
        run(*common,"--steps",5,"--out",out/"smoke")
        return
    runs = []
    for i, s in enumerate((773,774,775)[:a.samples]):
        path = out / f"sample_{s}"
        init = ["--steps",a.steps] if i==0 else ["--steps",0,"--load",runs[0]/"adapter.pt"]
        run(*common,*init,"--sample-seed",s,"--probes","--out",path)
        runs.append(path)
    run("evaluate_controls.py",*runs)
    reports = [json.loads((r/"control_scores.json").read_text()) for r in runs]
    summary = {"arm":a.arm,"sample_seeds":[r["sample_seed"] for r in reports],
               "joint_passes":sum(int(r["joint_pass"]) for r in reports),
               "n":len(runs),"runs":[r.name for r in runs]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
