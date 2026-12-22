"""Minimal single-scene Atlas-mechanism experiment using Wan2.2-TI2V-5B.

Use Python 3.10+, PyTorch 2.4+ with CUDA, recent diffusers (WanTransformer3DModel
with attn1, scale_shift_table, norm3 and ffn), accelerate, safetensors, numpy, pillow.
Place atlas_core.py alongside this file. See --help. Examples:

    python atlas_core.py
    python wan_atlas_demo.py --steps 5 --sample-steps 2 --size 128 --out smoke
    python wan_atlas_demo.py --steps 300 --out fit
    python wan_atlas_demo.py --steps 300 --out vfit --head velocity
    python wan_atlas_demo.py --steps 0 --load fit/adapter.pt --out check --probes

The default data are a deterministic pinhole scene with multiple depth layers,
four camera centers and two timestamps. To use your own scene, pass --data file.npz.
Required arrays: rgb [N,H,W,3] uint8, K [N,3,3] pixel corner convention, c2w
[N,4,4] OpenCV camera-to-world (right,down,forward), seconds [N] in seconds.
Use undistorted images, a fixed scene-wide spatial scale and modest camera translations.
Views 0,1 are the prefix at inference. Other views are candidates for two queries.
Default is in-sample. Add --holdout to exclude the final query during training.
For the fixture this excludes camera D at 1.5 seconds while retaining D at 0 seconds
and camera C at 1.5 seconds. Do not load an in-sample checkpoint for this test.

Ablations --blind-camera, --blind-time and --oracle change inference only.
--probes evaluates the built-in crossed controls with the SAME latent noise.
The code bypasses text cross-attention and reruns clean history instead of using
a KV cache. It preserves Wan's sequential MHA/FFN blocks and patch layout.
The direct head is a new linear map. The velocity variant reuses the Wan output.
Checkpoints contain trainable weights only. They do not include optimizer state.
"""
import hashlib
import platform
import time
import argparse
from pathlib import Path
import json
import math
import random
import importlib.metadata as metadata
import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from PIL import Image
from nearby_schedule import add_nearby_targets
from atlas_core import (
    DIT_PATCH_SIZE,
    LATENT_CHANNELS,
    PIXELS_PER_TOKEN,
    VAE_SPATIAL_STRIDE,
    LoRA,
    ViewAttention,
    conditions,
    flow_loss,
    sample_flow,
    self_test,
)


DEFAULT_BASE = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
DEFAULT_REVISION = "4c6ca6c2ded5c79550a3ca25555efc561112891a"


def fixture(size):
    # Intersect calibrated pinhole rays with three planes. Only the red disk moves.
    y, x = np.mgrid[:size, :size].astype(np.float32) + .5
    fx = 1.10 * size
    dx, dy = (x - size/2) / fx, (y - size/2) / fx
    poses, times, images = [], [], []
    for sec in (0., 1.5):
        for origin in (-.5, .5, -.23, .23):
            c = np.eye(4, dtype=np.float32)
            c[0,3] = origin
            X, Y = origin + 4.5*dx, 4.5*dy
            tile = (np.floor(2.2*X) + np.floor(2.2*Y)) % 2
            im = np.where(tile[..., None] > 0, [196,213,223], [126,157,183])
            im[(np.abs(origin + 3.2*dx - .52) < .23) & (np.abs(3.2*dy - .13) < .56)] = [13,111,74]
            disk = (origin + 2.3*dx + .27)**2 + (2.3*dy - (.48*sec - .36))**2 < .24**2
            im[disk] = [236,52,28]
            images.append(im.astype(np.uint8))
            poses.append(c)
            times.append(sec)
    K = np.array([[fx,0,size/2],[0,fx,size/2],[0,0,1]], np.float32)
    return np.stack(images), np.stack([K]*len(times)), np.stack(poses), np.array(times)


def inputs(args, device='cuda'):
    if args.data:
        with np.load(args.data, allow_pickle=False) as f:
            rgb, K, C, seconds = [f[key] for key in ("rgb", "K", "c2w", "seconds")]
    else:
        rgb, K, C, seconds = fixture(args.size)
    n, h, w, channels = rgb.shape
    assert n >= 4 and channels == 3 and rgb.dtype == np.uint8
    assert K.shape == (n,3,3) and C.shape == (n,4,4) and seconds.shape == (n,)
    assert all(np.isfinite(a).all() for a in (K,C,seconds))
    assert np.all(K[:,[0,1],[0,1]] > 0) and np.allclose(C[:,3,:], [0,0,0,1])
    assert np.allclose(np.linalg.det(C[:,:3,:3]), 1., atol=.01)
    assert np.allclose(C[:,:3,:3].transpose(0,2,1) @ C[:,:3,:3], np.eye(3), atol=.002)
    assert np.allclose(K[:,2,:], [0,0,1], atol=1e-5)
    assert np.all(np.abs(np.linalg.det(K)) > 1e-9)
    seconds = seconds.astype(np.float64)
    seconds -= seconds.min()
    K = K.astype(np.float32)
    K[:,0] *= args.size/w
    K[:,1] *= args.size/h
    rgb = torch.from_numpy(rgb).permute(0,3,1,2).float()/127.5 - 1
    rgb = F.interpolate(rgb, (args.size,args.size), mode="bilinear",
                        align_corners=False, antialias=True)
    if getattr(args,"crossed_layout",False):
        nearby = getattr(args, "nearby_views", False)
        expected_n = 10 if nearby else 8
        if n != expected_n or not (np.all(seconds[:4] == seconds[0])
                                    and np.all(seconds[4:8] == seconds[4]) and seconds[4] > seconds[0]):
            raise ValueError("Expected A0 B0 C0 D0 A1 B1 C1 D1 at two synchronized times")
        if not np.array_equal(C[:4],C[4:8]) or not np.array_equal(K[:4],K[4:8]):
            raise ValueError("Camera A/B/C/D metadata must match across time")
        if nearby and not (np.array_equal(seconds[8:10], seconds[[0,4]])
                           and np.array_equal(K[8], K[9]) and np.array_equal(C[8], C[9])
                           and np.all(np.linalg.norm(C[:4,:3,3] - C[8,:3,3], axis=1) > 1e-4)):
            raise ValueError("Expected one additional calibrated camera at the original two times")
        if np.linalg.norm(C[2,:3,3]-C[3,:3,3]) <= 1e-4:
            raise ValueError("Camera probe requires distinct C and D positions")
    return (rgb, torch.as_tensor(K, device=device, dtype=torch.float32),
            torch.as_tensor(C, device=device, dtype=torch.float32),
            torch.as_tensor(seconds, device=device, dtype=torch.float64))


def save_image(img, path):
    data = ((img.detach().float().cpu().clamp(-1,1) + 1)*127.5).round().byte()
    Image.fromarray(data.permute(1,2,0).numpy()).save(path)


def codec(model_id, revision):
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", revision=revision, torch_dtype=torch.float32)
    config = vae.config
    if (config.z_dim != LATENT_CHANNELS or config.patch_size != 2
            or config.scale_factor_spatial != VAE_SPATIAL_STRIDE):
        raise ValueError("Expected the Wan2.2-TI2V-5B VAE with 48 channels and spatial stride 16.")
    mean, std = config.latents_mean, config.latents_std
    if len(mean) != LATENT_CHANNELS or len(std) != LATENT_CHANNELS:
        raise ValueError("The VAE must supply one normalization mean and std per latent channel.")
    vae.eval().requires_grad_(False).cuda()
    mean, std = [torch.tensor(v, device="cuda", dtype=torch.float32).view(1,LATENT_CHANNELS,1,1,1)
                 for v in (mean,std)]
    return vae, mean, std


@torch.no_grad()
def encode_views(rgb, pack):
    vae, mean, std = pack
    # Always a one-frame video. Avoid mixing independent cameras in the temporal VAE.
    codes = []
    for im in rgb:
        latent = vae.encode(im[None,:,None].cuda()).latent_dist.mode()
        height, width = im.shape[-2:]
        expected = (1,LATENT_CHANNELS,1,height//VAE_SPATIAL_STRIDE,width//VAE_SPATIAL_STRIDE)
        if tuple(latent.shape) != expected:
            raise ValueError(f"Single-view VAE returned {tuple(latent.shape)}, expected {expected}.")
        codes.append(((latent-mean)/std)[0,:,0])
    return torch.stack(codes)


@torch.no_grad()
def decode_view(z, pack):
    vae, mean, std = pack
    sample = vae.decode(z[None,:,None].float()*std + mean).sample
    height, width = z.shape[-2:]
    expected = (1,3,1,height*VAE_SPATIAL_STRIDE,width*VAE_SPATIAL_STRIDE)
    if tuple(sample.shape) != expected:
        raise ValueError(f"Single-view VAE decoded {tuple(sample.shape)}, expected {expected}.")
    return sample[0,:,0].clamp(-1,1).cpu()


class OverfitModel(nn.Module):
    def __init__(self, args, wan=None):
        super().__init__()
        from diffusers import WanTransformer3DModel
        self.direct = args.head == "direct"
        self.recompute = not args.no_checkpoint
        if wan is None:
            wan = WanTransformer3DModel.from_pretrained(
                args.base, subfolder="transformer", revision=args.revision, torch_dtype=torch.bfloat16)
            if wan.config.num_attention_heads != 24 or len(wan.blocks) != 30:
                raise ValueError("Expected the 30-layer, 24-head Wan2.2-TI2V-5B transformer.")
        wan.requires_grad_(False)
        if (tuple(wan.config.patch_size) != DIT_PATCH_SIZE
                or wan.config.attention_head_dim != 128
                or wan.config.in_channels != LATENT_CHANNELS
                or wan.config.out_channels != LATENT_CHANNELS):
            raise ValueError("Expected a (1,2,2) DiT patch, 128 head channels, and 48 latent channels.")
        self.wan = wan
        self.drop_camera = getattr(args, "train_no_camera", False)
        self.drop_time = getattr(args, "train_no_time", False)
        self.blocks_attn = []
        for i, block in enumerate(wan.blocks):
            a = block.attn1
            for name in ("to_q", "to_k", "to_v"):
                setattr(a, name, LoRA(getattr(a, name), args.rank))
            a.to_out[0] = LoRA(a.to_out[0], args.rank)
            self.blocks_attn.append(ViewAttention(local=bool(i%2)))
        if self.direct:
            self.xhead = nn.Linear(wan.proj_out.in_features, wan.proj_out.out_features, bias=False)
            nn.init.zeros_(self.xhead.weight)
        else:
            wan.proj_out = LoRA(wan.proj_out, args.rank)

    def layer(self, i, h, mod, geom):
        block = self.wan.blocks[i]
        offset = block.scale_shift_table.float().unsqueeze(1)
        shift, scale, gate, shift2, scale2, gate2 = (mod + offset).unbind(dim=2)
        y = (block.norm1(h.float()) * (1.+scale) + shift).to(h.dtype)
        y = self.blocks_attn[i](block.attn1, y, rotary_emb=geom)
        h = (h.float() + y.float()*gate).to(h.dtype)
        # RGB-only. Text cross-attention is bypassed, so it cannot leak other views.
        y = (block.norm3(h.float()) * (1.+scale2) + shift2).to(h.dtype)
        return (h.float() + block.ffn(y).float()*gate2).to(h.dtype)

    def forward(self, z, t, geom):
        m, n = self.wan, geom[-1]
        S, channels, H, W = z.shape
        _, patch_h, patch_w = DIT_PATCH_SIZE
        rows, cols = H // patch_h, W // patch_w
        assert channels == LATENT_CHANNELS and H % patch_h == 0 and W % patch_w == 0
        assert len(t) == S and n == rows * cols and geom[4].shape == (S*n,S*n)
        dtype = m.patch_embedding.weight.dtype
        raw = z.permute(1,0,2,3)[None].to(dtype)
        h = m.patch_embedding(raw).flatten(2).transpose(1,2).contiguous()
        e = m.condition_embedder
        # Reuse Wan timestep weights. Compute once per view, then share across its patches.
        # Diffusers can keep time_embedder in fp32 even with BF16 DiT weights.
        t_dtype = next(e.time_embedder.parameters()).dtype
        emb = e.time_embedder(e.timesteps_proj(1000.*t.float()).to(t_dtype)).to(dtype)
        mod = e.time_proj(e.act_fn(emb).to(e.time_proj.weight.dtype)).float()
        mod = mod.reshape(1,S,6,-1).repeat_interleave(n,1)
        for i in range(len(m.blocks)):
            if self.recompute and torch.is_grad_enabled():
                def run(a, idx=i):
                    return self.layer(idx, a, mod, geom)
                h = checkpoint(run, h, use_reentrant=False)
            else:
                h = self.layer(i, h, mod, geom)
        if self.direct:
            y = self.xhead(h.float())
        else:
            shift, scale = (m.scale_shift_table.float() + emb.float()[:,None,:]).unbind(1)
            h = m.norm_out(h.float()).reshape(S,n,-1)
            h = h * (1 + scale[:,None,:]) + shift[:,None,:]
            y = m.proj_out(h.to(dtype)).float()
        y = y.reshape(S,rows,cols,patch_h,patch_w,channels)
        return y.permute(0,5,1,3,2,4).reshape(S,channels,H,W)


def scale_camera_translations(data, factor):
    """Change the common scene unit used by the RICE pose transforms."""
    if factor == 1.:
        return data
    rgb, intrinsics, poses, seconds = data
    poses = poses.clone()
    poses[:, :3, 3] *= factor
    return rgb, intrinsics, poses, seconds


def make_geom(data, ids, teacher, blind_cam=False, blind_time=False):
    rgb, K, C, sec = data
    grid = (rgb.shape[-2] // PIXELS_PER_TOKEN, rgb.shape[-1] // PIXELS_PER_TOKEN)
    return conditions(K[ids], C[ids], sec[ids], grid,
                      teacher, no_camera=blind_cam, no_time=blind_time)


@torch.no_grad()
def leak_check(model, data, latent, ids, tol=.08):
    """Test all rows. A forbidden perturbation keeps every supplied noisy copy fixed."""
    z, t = sample_flow(latent[ids])
    v = len(ids)
    def geo(seq, train):
        return make_geom(data,seq,train,model.drop_camera,model.drop_time)
    geom = geo(ids, True)
    together = model(z,t,geom)
    math_together = None
    report = []
    for i in range(v):
        j = v-1+i
        allowed = [*range(i),j]
        prefix_geom = geo(ids[:i+1],False)
        pred = model(z[allowed],t[allowed],prefix_geom)[-1]
        ref = together[j]
        rmse = (ref-pred).square().mean().sqrt().item()
        relative = rmse / max(ref.square().mean().sqrt().item(),.01)
        corrupted = z.clone()
        banned = [k for k in range(len(z)) if k not in allowed]
        corrupted[banned] = torch.randn_like(corrupted[banned]) * 3.
        delta = (ref-model(corrupted,t,geom)[j]).abs().max().item()
        response = 0.
        if i:
            history = z.clone()
            history[i-1] = torch.randn_like(history[i-1])
            response = (ref-model(history,t,geom)[j]).square().mean().sqrt().item()
        native_relative = relative
        backend = "native"
        if relative > tol and delta <= 1e-4:
            # Packed and short calls may select different fused SDPA kernels.
            # Use the same math kernel to confirm the prefix equivalence, while
            # keeping the real native-kernel forbidden/history perturbation checks.
            with sdpa_kernel(SDPBackend.MATH):
                if math_together is None:
                    math_together = model(z,t,geom)
                math_ref = math_together[j]
                math_pred = model(z[allowed],t[allowed],prefix_geom)[-1]
            rmse = (math_ref-math_pred).square().mean().sqrt().item()
            relative = rmse / max(math_ref.square().mean().sqrt().item(),.01)
            backend = "sdpa_math"
        row = dict(query=i, packed_rmse=rmse, normalized_rmse=relative,
                   native_normalized_rmse=native_relative, prefix_backend=backend,
                   forbidden_max=delta, allowed_history_rms=response)
        print("causal check", row, flush=True)
        measured = (rmse, relative, native_relative, delta, response)
        if not all(math.isfinite(x) for x in measured) or delta > 1e-4 or relative > tol:
            raise RuntimeError(f"Causal/prefix test failed {row}. Check precision and layout.")
        report.append(row)
    if not any(r["allowed_history_rms"] > 1e-7 for r in report):
        raise RuntimeError("All previous-view perturbations have zero effect. Check for constant output.")
    return report


@torch.no_grad()
def generate(model, data, latent, args, ids, oracle=False, cam=False, time=False, skip_noise=False, wrong_id=None):
    context = latent[ids[:2]]
    rng = torch.Generator(device="cuda").manual_seed(args.sample_seed)
    predictions = []
    if skip_noise:
        # Compare predicting D independently vs after C with identical initial noise for D.
        torch.randn(latent.shape[1:], generator=rng, device="cuda")
    for j in range(2, len(ids)):
        geo = make_geom(data, ids[:j+1], False, cam or model.drop_camera, time or model.drop_time)
        z = torch.randn(latent.shape[1:], generator=rng, device="cuda")
        t = z.new_zeros(j+1)
        for a in range(args.sample_steps, 0, -1):
            s = a / args.sample_steps
            t[-1] = s
            y = model(torch.cat((context, z[None])), t, geo)[-1]
            velocity = (z-y)/s if model.direct else y
            z = z - velocity / args.sample_steps
        predictions.append(z)
        # Re-evaluated at t=0 as clean history in the next call.
        if j + 1 < len(ids):
            previous = latent[ids[j]] if oracle else z
            if wrong_id is not None:
                previous = latent[wrong_id]
            context = torch.cat((context, previous[None]))
    return predictions

def training_sequence(ids, candidates, fixed, order_mix, order_rng, sequence_rng):
    if fixed:
        return ids
    # Keep the original draw so later camera dropout draws stay paired.
    sampled = ids[:2] + sequence_rng.sample(candidates, 2)
    if order_rng is not None and order_rng.random() < order_mix:
        return ids
    return sampled


def training_schedule(ids, candidates, args, *, stratify_after=None):
    sequence_rng = random.Random(args.seed)
    order_rng = random.Random(args.seed + 2_000_003) if args.rollout_order_mix else None
    schedule = []
    for _ in range(args.steps):
        seq = training_sequence(ids, candidates, args.fixed, args.rollout_order_mix,
                                order_rng, sequence_rng)
        schedule.append((seq, sequence_rng.random() < args.camera_drop))
    if not args.stratify_probe_orders or args.fixed:
        return schedule

    probe_rng = random.Random(args.seed + 3_000_003)
    if stratify_after is None:
        return stratify_schedule(schedule, ids, candidates, probe_rng)
    if not isinstance(stratify_after, int) or not 0 < stratify_after < len(schedule):
        raise ValueError("Stratification boundary must be inside the training schedule")
    # Freeze the balanced prefix so a longer run replays the shorter experiment.
    prefix = stratify_schedule(schedule[:stratify_after], ids, candidates, probe_rng)
    suffix = stratify_schedule(schedule[stratify_after:], ids, candidates, probe_rng)
    return prefix + suffix


def stratify_schedule(schedule, ids, candidates, probe_rng):
    # Only view IDs and an independent order RNG determine strata membership.
    # Preserve the formal rollout steps and retain existing probe steps up to their quotas.
    camera_probe, time_probe = candidates[1:3]
    probe_slots = [i for i, (seq, _) in enumerate(schedule) if seq != ids]
    camera_quota = (len(probe_slots) + 1) // 2
    remaining = {camera_probe: camera_quota, time_probe: len(probe_slots) - camera_quota}
    available = []
    for i in probe_slots:
        first_query = schedule[i][0][2]
        if remaining.get(first_query, 0):
            remaining[first_query] -= 1
        else:
            available.append(i)
    probes = [target for target, quota in remaining.items() for _ in range(quota)]
    probe_rng.shuffle(probes)
    for i, target in zip(available, probes, strict=True):
        seq, dropped = schedule[i]
        # Keep the original last query when it is distinct from the new first query.
        last_query = seq[2] if seq[3] == target else seq[3]
        schedule[i] = (seq[:2] + [target, last_query], dropped)
    return schedule


def load_endpoint_plan(plan, args, signature, schedule, device):
    if signature != plan["data_sha256"] or any(getattr(args, key) != value
                                               for key, value in plan["config"].items()):
        raise ValueError("Endpoint plan belongs to a different dataset or training configuration")
    if [(seq, dropped) for seq, dropped in zip(plan["orders"], plan["camera_off"], strict=True)] != schedule:
        raise ValueError("Endpoint plan does not match the planned training sequence or camera dropout")
    times = torch.tensor(plan["baseline_t"], dtype=torch.float32, device=device)
    mask = torch.tensor(plan["endpoint_mask"], dtype=torch.bool, device=device)
    if times.shape != (args.steps, 4) or times.shape != mask.shape:
        raise ValueError("Endpoint plan needs four views per training step")
    if int((times == 1).sum()) != int(mask.sum()):
        raise ValueError("Endpoint plan must preserve the global count of t=1")
    return times, mask


def train_and_sample(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This training demo needs CUDA with BF16. Core unit checks run on CPU.")
    self_test()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = inputs(args)
    rgb = data[0]
    crossed = not args.data or args.crossed_layout
    candidates = [2,3,6,7] if crossed else list(range(2, len(rgb)))
    ids = [0,1,8,9] if args.nearby_views and args.fixed else [0,1,candidates[0],candidates[-1]]
    if args.holdout:
        if len(candidates) < 3 or args.fixed:
            raise ValueError("Use --holdout with at least five views and without --fixed")
        candidates = candidates[:-1]
    dataset_hash = hashlib.sha256()
    for tensor in data:
        dataset_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    signature = dataset_hash.hexdigest()
    if args.load:
        cfg = json.loads((args.load.parent/"config.json").read_text(encoding="utf-8"))
        for key in ("head","rank","size","holdout","base","revision","train_no_camera","train_no_time","fixed"):
            if cfg.get(key) != getattr(args,key):
                raise ValueError(f"Adapter and current configuration disagree on {key}")
        if cfg.get("crossed_layout",False) != args.crossed_layout:
            raise ValueError("Adapter and evaluation disagree on crossed_layout")
        if cfg.get("camera_translation_scale", 1.) != args.camera_translation_scale:
            raise ValueError("Adapter and evaluation disagree on camera_translation_scale")
        manifest = json.loads((args.load.parent/"manifest.json").read_text(encoding="utf-8"))
        if manifest["data_sha256"] != signature:
            raise ValueError("Input dataset differs from the original run.")
        if args.holdout and ids[-1] in manifest["train_pool"]:
            raise ValueError("Holdout contamination in original run")
    # Hash the original paired observations before changing the RICE scene unit.
    data = scale_camera_translations(data, args.camera_translation_scale)
    args.out.mkdir(parents=True, exist_ok=False)
    train_pool = ids if args.fixed else [0,1]+candidates+([8,9] if args.nearby_views else [])
    manifest = dict(data_sha256=signature, train_pool=train_pool,
                    eval_ids=ids, excluded=[ids[-1]] if args.holdout else [],
                    base=args.base, revision=args.revision,
                    versions={p:metadata.version(p) for p in ("torch","numpy","diffusers","pillow","accelerate")},
                    device=torch.cuda.get_device_name(), python=platform.python_version(),
                    cuda=torch.version.cuda, phase="training" if args.steps else "evaluation")
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2),encoding="utf-8")
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    pack = codec(args.base, args.revision)
    # Holdout RGB is never sent into the VAE until optimization has finished.
    train_rgb = rgb[:-1] if args.holdout else rgb
    latent = encode_views(train_rgb, pack)
    if args.holdout:
        assert ids[-1] == len(rgb)-1
        latent = torch.cat((latent, torch.zeros_like(latent[:1])))
    latent_side = args.size // VAE_SPATIAL_STRIDE
    assert latent.shape == (len(rgb),LATENT_CHANNELS,latent_side,latent_side)
    if not torch.isfinite(latent).all():
        raise RuntimeError("Nonfinite VAE latents")
    pack[0].cpu()
    torch.cuda.empty_cache()
    model = OverfitModel(args).cuda()
    params = {k:p for k,p in model.named_parameters() if p.requires_grad}
    print("Trainable parameters", sum(p.numel() for p in params.values()))
    if args.load:
        state = torch.load(args.load, map_location="cpu", weights_only=True)
        if set(params) != set(state):
            raise ValueError("Check --head, --rank and --base against the saved config")
        with torch.no_grad():
            for key, p in params.items():
                p.copy_(state[key])
    opt = torch.optim.AdamW(list(params.values()), lr=args.lr, weight_decay=0.)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    groups = {"head":[p for k,p in params.items() if k.startswith("xhead.")],
              "up":[p for k,p in params.items() if ".up." in k],
              "down":[p for k,p in params.items() if ".down." in k]}
    def grad_max(group):
        vals = [p.grad.detach().abs().max() for p in group if p.grad is not None]
        return torch.stack(vals).max().item() if vals else 0.
    def save(step):
        torch.save({k:p.detach().cpu() for k,p in params.items()}, args.out/f"step_{step}.pt")
    plan = None
    if args.steps and args.endpoint_plan:
        plan = json.loads(args.endpoint_plan.read_text(encoding="utf-8"))
    boundary = None if plan is None else plan.get("stratify_after")
    schedule = training_schedule(ids, candidates, args, stratify_after=boundary)
    if args.nearby_views and not args.fixed:
        schedule = add_nearby_targets(schedule, plan["nearby_replacements"])
    endpoint_plan = None if plan is None else load_endpoint_plan(plan, args, signature, schedule, latent.device)
    high_noise_generator = None
    if args.high_noise_mix:
        high_noise_generator = torch.Generator(device=latent.device).manual_seed(args.seed + 1_000_003)
    with (args.out/"loss.csv").open("w") as log, (args.out/"noise_stats.csv").open("w") as noise_log:
        print("step,query_order,target_view,clean_prefix,camera_off,t,weighted_loss,x0_mse", file=noise_log)
        print("step,loss,loss_1,loss_2,loss_3,loss_4,grad_norm,q1,q2,camera_off,head_grad,up_grad,down_grad", file=log)
        for i, (seq, camera_dropped) in enumerate(schedule, start=1):
            x = latent[seq]
            plan_step = None
            if endpoint_plan is not None:
                plan_step = (endpoint_plan[0][i-1], endpoint_plan[1][i-1])
            z, t = sample_flow(x, high_noise_mix=args.high_noise_mix,
                               high_noise_generator=high_noise_generator, endpoint_plan=plan_step)
            dropped = camera_dropped or model.drop_camera
            geom = make_geom(data,seq,True,dropped,model.drop_time)
            opt.zero_grad(set_to_none=True)
            pred = model(z, t, geom)
            losses = flow_loss(x,z,t,pred,model.direct)
            loss = losses.mean()
            loss.backward()
            grads = ([grad_max(g) for g in groups.values()]
                     if i <= 5 or i % 50 == 0 else ["","",""])
            norm = nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            opt.step()
            weighted = losses.detach()
            noisy_t = t[-len(seq):].float()
            # Recover the view MSE from Eq. B2 without adding any loss or gradients.
            x0_mse = weighted * noisy_t.clamp_min(.05).square()
            noise_rows = torch.stack((noisy_t, weighted, x0_mse), dim=1).tolist()
            print(i,loss.item(),*(row[1] for row in noise_rows),norm.item(),*seq[2:],int(dropped),*grads,sep=",",file=log,flush=True)
            for j, (level, per_view_loss, mse) in enumerate(noise_rows):
                prefix = "/".join(map(str, seq[:j]))
                print(i, j + 1, seq[j], prefix, int(dropped), level, per_view_loss, mse,
                      sep=",", file=noise_log)
            noise_log.flush()
            if i == 1 or i % 10 == 0:
                print(f"{i}  loss {loss.item():.5f}  peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
                      flush=True)
            if i in (50,100,300) and i != args.steps:
                save(i)
    if args.steps:
        torch.save({k:p.detach().cpu() for k,p in params.items()}, args.out/"adapter.pt")
    if args.steps:
        del pred, loss, losses
    torch.cuda.synchronize()
    manifest.update(train_seconds=time.perf_counter()-started if args.steps else 0.,
                    train_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if args.steps else None,
                    trainable_parameters=sum(p.numel() for p in params.values()))
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    del opt, groups
    model.eval()
    audit_ids = [0,1,candidates[0],candidates[-1]] if args.holdout else ids
    report = leak_check(model,data,latent,audit_ids)
    (args.out/"causality.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    results = {}
    def run(label, seq, **kw):
        result = generate(model,data,latent,args,seq,**kw)
        for j, (target, z) in enumerate(zip(seq[2:],result)):
            results[f"{label}_{j+1}_view{target}"] = (target,z.cpu())
    run("rollout", ids, oracle=args.oracle, cam=args.blind_camera, time=args.blind_time)
    if args.probes:
        run("teacher", ids, oracle=True)
        run("wrong_history", ids, wrong_id=6 if crossed else 0)
        run("no_previous", [0,1,ids[-1]], skip_noise=True)
        run("no_camera", ids, cam=True)
        run("no_time", ids, time=True)
        if crossed:
            # Same seeds and context for the C0/D0 and C0/C1 controls.
            run("change_camera", [0,1,3])
            run("change_time", [0,1,6])
    del model, params
    torch.cuda.empty_cache()
    pack[0].cuda()
    if args.holdout:
        latent[-1:] = encode_views(rgb[-1:],pack)
    for i, im in enumerate(rgb):
        save_image(im,args.out/f"truth_{i}.png")
    metrics = {}
    for i in sorted({v[0] for v in results.values()}):
        reconstruction = decode_view(latent[i],pack)
        save_image(reconstruction, args.out/f"vae_{i}.png")
        mse = (reconstruction-rgb[i]).square().mean().item()
        metrics[f"vae_{i}"] = dict(target=i, psnr=10*math.log10(4/max(mse,1e-12)))
    previews = []
    for name, (target,z) in results.items():
        img = decode_view(z.cuda(),pack)
        save_image(img,args.out/f"{name}.png")
        mse = (img-rgb[target]).square().mean().item()
        metrics[name] = dict(target=target, psnr=10*math.log10(4/max(mse,1e-12)))
        previews.append(torch.cat((rgb[target],img),dim=2))
    save_image(torch.cat(previews,dim=1),args.out/"truth_vs_generated.png")
    (args.out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default=DEFAULT_BASE)
    p.add_argument("--revision", help="Hugging Face revision for a remote --base")
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-seed", type=int, default=773)
    p.add_argument("--train-no-time", action="store_true")
    p.add_argument("--train-no-camera", action="store_true")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--camera-drop", type=float, default=.1)
    p.add_argument("--high-noise-mix", type=float, default=0.,
                   help="Probability of U[.95,.999] among the non-endpoint draws")
    p.add_argument("--rollout-order-mix", type=float, default=0.,
                   help="Probability of using the formal rollout order during random training")
    p.add_argument("--stratify-probe-orders", action="store_true",
                   help="Balance built-in camera and time probe prefixes on non-rollout training steps")
    p.add_argument("--endpoint-plan", type=Path, help="Paired endpoint reallocation for training")
    p.add_argument("--camera-translation-scale", type=float, default=1.,
                   help="Common multiplier on camera translations in RICE")
    p.add_argument("--head", choices=("direct","velocity"), default="direct")
    p.add_argument("--load", type=Path)
    p.add_argument("--sample-steps", type=int, default=16)
    p.add_argument("--no-checkpoint", action="store_true", help="disable gradient checkpointing")
    p.add_argument("--fixed", action="store_true", help="one fixed target pair for debugging")
    p.add_argument("--holdout", action="store_true", help="exclude final query from every training sequence")
    p.add_argument("--probes", action="store_true")
    p.add_argument("--crossed-layout", action="store_true",
                   help="Use a calibrated 8-view data file in A0 B0 C0 D0 A1 B1 C1 D1 order")
    p.add_argument("--nearby-views", action="store_true",
                   help="Append one calibrated training camera at both crossed-layout times")
    p.add_argument("--blind-camera", action="store_true")
    p.add_argument("--blind-time", action="store_true")
    p.add_argument("--oracle", action="store_true")
    args = p.parse_args()
    if Path(args.base).is_dir():
        if args.revision is not None:
            p.error("Use --revision only with a Hugging Face repo ID.")
        args.base = str(Path(args.base).resolve())
    elif args.base == DEFAULT_BASE and args.revision is None:
        args.revision = DEFAULT_REVISION
    if args.size < 64 or args.size % PIXELS_PER_TOKEN:
        p.error(f"--size must be a multiple of {PIXELS_PER_TOKEN} and at least 64.")
    if args.steps < 0 or args.rank < 1 or args.sample_steps < 1:
        p.error("Use non-negative --steps, positive --rank and positive --sample-steps.")
    if not math.isfinite(args.camera_translation_scale) or args.camera_translation_scale <= 0:
        p.error("--camera-translation-scale must be positive and finite")
    if args.crossed_layout and not args.data:
        p.error("--crossed-layout requires --data")
    if args.nearby_views and (not args.crossed_layout or args.holdout or not args.endpoint_plan):
        p.error("Nearby view training requires the separate crossed-layout data and paired endpoint plan")
    if args.stratify_probe_orders and (args.holdout or (args.data and not args.crossed_layout)):
        p.error("Probe order stratification requires crossed view roles and no holdout")
    if not 0 <= args.rollout_order_mix <= 1:
        p.error("--rollout-order-mix must be between 0 and 1")
    if args.holdout and args.rollout_order_mix:
        p.error("Rollout order mixing would send the held-out view into training")
    if not 0 <= args.high_noise_mix <= 1:
        p.error("--high-noise-mix must be between 0 and 1")
    if not 0 <= args.camera_drop <= 1 or args.lr <= 0:
        p.error("Check camera-drop and learning rate")
    if args.load and args.steps > 0:
        p.error("--load is evaluation-only. Run each training arm from the original base.")
    if args.steps == 0 and not args.load:
        p.error("Evaluation requires --load")
    if (args.oracle or args.blind_camera or args.blind_time) and args.probes:
        p.error("Run --probes without other inference switches")
    train_and_sample(args)
