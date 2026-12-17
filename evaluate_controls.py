"""Score built-in --probes outputs. No Torch or GPU needed for scoring."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image


def load(folder, key):
    with Image.open(folder/(key+".png")) as f:
        return np.asarray(f.convert("RGB"), dtype=np.float64)


def red(im):
    r,g,b = np.moveaxis(im,-1,0)
    return (r>150)&(r-g>70)&(r-b>70)


def center(im, truth):
    mask = red(im)
    frac = mask.sum()/max(1,red(truth).sum())
    if frac < .4 or frac > 2 or not mask.any():
        return None
    return np.argwhere(mask).mean(0)[::-1]/np.array(im.shape[1::-1])


def score(folder, fname):
    config = json.loads((folder/"config.json").read_text())
    if config["data"] is not None or not config["probes"]:
        raise ValueError("Only for built-in fixture with --probes")
    ref = {i:load(folder,"truth_"+str(i)) for i in (2,3,6,7)}
    keys = {2:"rollout_1_view2", 3:"change_camera_1_view3",
            6:"change_time_1_view6",7:"rollout_2_view7"}
    rec = {i:load(folder,k) for i,k in keys.items()}
    target = {i:center(v,v) for i,v in ref.items()}
    got = {i:center(v,ref[i]) for i,v in rec.items()}
    report = {"folder":str(folder),"sample_seed":config["sample_seed"],
              "holdout":config["holdout"], "predicted_centers":{str(i):v.tolist() if v is not None
                                                               else None for i,v in got.items()}}
    for label,i,axis in (("camera",3,0),("time",6,1)):
        gt = target[i]-target[2]
        obj = {"expected_xy":gt.tolist(),"measured_xy":None,"pass":False}
        if got[i] is not None and got[2] is not None:
            delta = got[i]-got[2]
            obj["measured_xy"] = delta.tolist()
            obj["pass"] = bool(delta[axis]*gt[axis]>0 and np.max(np.abs(delta-gt))<.08
                               and all(np.max(np.abs(got[j]-target[j]))<.08 for j in (2,i)))
        report[label] = obj
    report["D1_center_pass"] = bool(got[7] is not None and np.max(np.abs(got[7]-target[7]))<.08)
    report["joint_pass"] = (report["camera"]["pass"] and report["time"]["pass"]
                            and report["D1_center_pass"])
    diag = {}
    roi = red(ref[7]) | red(ref[3])
    for k in ("rollout_2_view7","teacher_2_view7","wrong_history_2_view7","no_previous_1_view7",
              "no_time_2_view7","no_camera_2_view7","vae_7"):
        im = load(folder,k)
        def psnr(region):
            return 10*math.log10(255**2/max(float(np.mean(region**2)),1e-9))
        diag[k] = {"full_psnr":psnr(im-ref[7]),"motion_roi_psnr":psnr((im-ref[7])[roi])}
    report["D1"] = diag
    report["teacher_vs_wrong_mean_abs_255"] = float(np.abs(
        load(folder,"teacher_2_view7")-load(folder,"wrong_history_2_view7")).mean())
    (folder/fname).write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report,config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    args = p.parse_args()
    results = [score(path,"control_scores.json") for path in args.runs]
    def key(cfg):
        return tuple(cfg.get(k) for k in ("base","revision","seed","head","holdout","size","rank",
                                          "sample_steps","fixed","train_no_camera","train_no_time"))
    if len({key(cfg) for _,cfg in results}) != 1:
        raise ValueError("Use one model and one evaluation protocol per invocation")
    if len({row["sample_seed"] for row,_ in results}) != len(results):
        raise ValueError("Duplicate sample seeds")
    passed = sum(r["joint_pass"] for r,_ in results)
    print(json.dumps({"joint_passes":passed,"n":len(results),"results":[x[0] for x in results]},indent=2))


if __name__ == "__main__":
    main()
