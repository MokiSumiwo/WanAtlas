"""Atlas-style view attention and rectified flow for Wan2.2-TI2V-5B.
Research prototype for short, calibrated RGB sequences. Run python atlas_core.py.
Based on arXiv:2612.12474, Sections 3.1, A.3 and B.1. No model weights included.
One scene per forward. Pixel centers at (0.5,0.5). Poses are OpenCV c2w.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

LATENT_CHANNELS = 48
VAE_SPATIAL_STRIDE = 16
DIT_PATCH_SIZE = (1, 2, 2)
PIXELS_PER_TOKEN = VAE_SPATIAL_STRIDE * DIT_PATCH_SIZE[1]


def visibility(views, teacher, device="cpu"):
    """Rows query, columns key. SDPA True = allowed. No within-view causal mask."""
    ids = torch.arange(views, device=device)
    if teacher:
        ids = torch.cat((ids[:-1], ids))
    n = ids.numel()
    clean_key = torch.arange(n, device=device) < (views - 1)
    past = ids[:, None] > ids[None, :]
    return (past & clean_key[None, :]) | torch.eye(n, device=device, dtype=torch.bool)


def sample_flow(x, *, high_noise_mix=0.0, high_noise_generator=None, endpoint_plan=None):
    """x is [V,48,H/16,W/16]. Return [clean 0:V-1, noisy 0:V] and block times."""
    v, _, h, w = x.shape
    _, patch_h, patch_w = DIT_PATCH_SIZE
    tokens_per_view = (h // patch_h) * (w // patch_w)
    shift = 1.1 + 0.5 * math.log(tokens_per_view / 256)
    t = (torch.randn(v, device=x.device) + shift).sigmoid()
    pure_noise = torch.rand_like(t) < .1
    if high_noise_mix:
        if high_noise_generator is None:
            raise ValueError("High-noise mixing requires a separate RNG")
        # The extra draws leave the baseline times, endpoint mask and eps RNG paired.
        mix = torch.rand(v, device=x.device, dtype=t.dtype, generator=high_noise_generator)
        high_t = torch.rand(v, device=x.device, dtype=t.dtype, generator=high_noise_generator)
        t = torch.where(mix < high_noise_mix, .95 + (.999 - .95) * high_t, t)
    if endpoint_plan is not None:
        expected_t, planned_endpoint = endpoint_plan
        recorded_t = torch.where(pure_noise, torch.ones_like(t), t)
        if not torch.equal(recorded_t, expected_t):
            raise RuntimeError("Baseline timesteps differ from the paired endpoint plan")
        # Keep both original generators and use the original continuous draw for released slots.
        pure_noise = planned_endpoint
    t = torch.where(pure_noise, torch.ones_like(t), t)
    eps = torch.randn_like(x.float())
    z = torch.lerp(x.float(), eps, t[:, None, None, None])
    return torch.cat((x[:-1].float(), z)), torch.cat((t[:-1] * 0, t))


def flow_loss(x, z, t, prediction, direct_x=False):
    """Eq. B2. A fixed skip converts the pretrained velocity head into x0.
    direct_x=True instead expects a genuine direct x0 prediction.
    """
    v = len(x)
    tv = t[-v:, None, None, None].float()
    y = prediction[-v:].float()
    xhat = y if direct_x else z[-v:].float() - tv * y
    return ((xhat - x.float()) / tv.clamp_min(.05)).square().flatten(1).mean(1)


def conditions(K, c2w, seconds, grid, teacher, no_camera=False, no_time=False):
    """grid = (rows, columns) of 32x32 image patches. No absolute view index."""
    dev, v = K.device, len(K)
    h, w = grid
    y, x = torch.meshgrid(torch.arange(h, device=dev).float() + .5,
                          torch.arange(w, device=dev).float() + .5, indexing="ij")
    pix = torch.stack((PIXELS_PER_TOKEN*x, PIXELS_PER_TOKEN*y, torch.ones_like(x)), -1)
    pix = pix.reshape(-1, 3)
    z = F.normalize(pix @ torch.linalg.inv(K.float()).transpose(-1, -2), dim=-1)
    down = z.new_tensor([0., 1., 0.]).expand_as(z)
    right = F.normalize(torch.linalg.cross(down, z), dim=-1)
    axes = torch.stack((right, torch.linalg.cross(z, right), z), -1)
    T = torch.eye(4, device=dev).repeat(v, h*w, 1, 1)
    T[:, :, :3, :3] = c2w.float()[:, None, :3, :3] @ axes
    T[:, :, :3, 3] = c2w.float()[:, None, :3, 3]
    sec = seconds.to(torch.float64)
    sec = (sec - sec.min()).float()
    if no_time:
        sec = torch.zeros_like(sec)
    def bands(pos, count):
        freq = 10000. ** (-torch.arange(count, device=dev).float() / count)
        return pos[..., None] * freq
    phase = torch.cat((bands(sec[:, None].expand(-1, h*w), 14),
                       bands((y.flatten() - h/2).expand(v, -1), 20),
                       bands((x.flatten() - w/2).expand(v, -1), 20)), -1)
    def pack(a):
        if teacher:
            a = torch.cat((a[:-1], a))
        return a.flatten(0, 1)
    T = pack(T)
    if no_camera:
        # Whole-sample null operator in the Q/K-only variant.
        qi = torch.eye(4, device=dev).expand_as(T)
        kt = torch.diag(T.new_tensor([1., 1., 1., -1.])).expand_as(T)
    else:
        qi, kt = torch.linalg.inv(T), T.transpose(-1, -2)
    phase = pack(phase)[None, :, None, :]
    allowed = visibility(v, teacher, dev)
    mask = allowed.repeat_interleave(h*w, 0).repeat_interleave(h*w, 1)
    return phase.cos(), phase.sin(), qi, kt, mask, h*w


def encode(q, cos, sin, transform):
    """[B,L,heads,128]. Reuse corresponding Wan time/row/column bands.
    Q and K undergo the same permutation, preserving their unrotated dot product.
    """
    tm, row, col = q.float().split((44, 42, 42), dim=-1)
    space = torch.cat((tm[..., :28], row[..., :40], col[..., :40]), -1)
    a, b = space[..., 0::2], space[..., 1::2]
    rope = torch.stack((a*cos - b*sin, a*sin + b*cos), -1).flatten(-2)
    cam = torch.cat((tm[..., 28:], row[..., 40:], col[..., 40:]), -1)
    cam = cam.unflatten(-1, (5, 4)) @ transform[None, :, None]
    return torch.cat((rope, cam.flatten(-2)), -1).to(q.dtype)


class ViewAttention:
    """Replacement for Diffusers Wan self-attention only. Geometry is per call."""
    def __init__(self, local):
        self.local = local

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, rotary_emb=None, **kwargs):
        assert encoder_hidden_states is None and attention_mask is None
        cos, sin, qi, kt, mask, n = rotary_emb
        u = hidden_states
        b, length, d = u.shape
        def heads(a):
            return a.reshape(b, length, attn.heads, 128)
        q = encode(heads(attn.norm_q(attn.to_q(u))), cos, sin, qi)
        k = encode(heads(attn.norm_k(attn.to_k(u))), cos, sin, kt)
        v = heads(attn.to_v(u))
        q, k = q.to(v.dtype), k.to(v.dtype)
        if self.local:
            q, k, v = [a.reshape(-1, n, attn.heads, 128) for a in (q, k, v)]
            mask = None
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                             v.transpose(1, 2), attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, length, d)
        return attn.to_out[1](attn.to_out[0](out))


class LoRA(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x.float())).to(x.dtype)


def self_test():
    torch.manual_seed(3)
    target = torch.tensor([[1,0,0,0,0], [1,1,0,0,0], [0,0,1,0,0],
                           [1,0,0,1,0], [1,1,0,0,1]], dtype=torch.bool)
    assert torch.equal(visibility(3, True), target)
    assert torch.equal(visibility(3, False), torch.ones(3,3).tril().bool())
    K = torch.tensor([[60.,0.,32.],[0.,60.,32.],[0.,0.,1.]]).repeat(3,1,1)
    C = torch.eye(4).repeat(3,1,1)
    C[:,0,3] = torch.tensor([0.,.4,.7])
    t = torch.tensor([0., .8, .2])
    G = torch.tensor([[0.,-1.,0.,1.],[1.,0.,0.,2.],[0.,0.,1.,-3.],[0.,0.,0.,1.]])
    q, k, val = torch.randn(3, 1, 20, 2, 128)
    def result(c, sec, keys=k):
        co, si, inv, tr, mask, _ = conditions(K, c, sec, (2,2), True)
        a = encode(q, co, si, inv).transpose(1,2)
        b = encode(keys, co, si, tr).transpose(1,2)
        return F.scaled_dot_product_attention(a,b,val.transpose(1,2),attn_mask=mask)
    base = result(C, t)
    torch.testing.assert_close(base, result(G @ C, t+2), atol=2e-5, rtol=2e-5)
    changed = k.clone()
    changed[:,4:8] += 100
    torch.testing.assert_close(base[:,:,12:16], result(C,t,changed)[:,:,12:16])
    assert not torch.allclose(base, result(C, t*0))
    x = torch.randn(3,LATENT_CHANNELS,8,8)
    z, s = sample_flow(x)
    assert torch.allclose(flow_loss(x,z,s,torch.cat([x[:-1],x]),True), torch.zeros(3))
    print("Core checks passed: visibility, SE(3), time origin, causality, flow.")


if __name__ == "__main__":
    self_test()
