"""Offline tests. Tiny DiT uses the installed Diffusers package and no remote weights."""
from types import SimpleNamespace
import unittest
import torch
import numpy as np
from atlas_core import (
    DIT_PATCH_SIZE,
    LATENT_CHANNELS,
    VAE_SPATIAL_STRIDE,
    conditions,
    flow_loss,
    sample_flow,
    self_test,
    visibility,
)
from wan_atlas_demo import fixture, OverfitModel, leak_check, make_geom


class Contract(unittest.TestCase):
    def test_core(self):
        self_test()

    def test_masks(self):
        for v in (1, 2, 3, 4, 8):
            g = visibility(v, True)
            self.assertEqual(tuple(g.shape), (2*v-1,2*v-1))
            for i in range(v):
                self.assertEqual(g[v-1+i].nonzero().flatten().tolist(), list(range(i))+[v-1+i])
                if i < v-1:
                    self.assertEqual(g[i].nonzero().flatten().tolist(), list(range(i+1)))
            self.assertTrue(torch.equal((g.float() @ g.float()) > 0, g))

    def test_flow(self):
        x = torch.randn(4,LATENT_CHANNELS,8,8)
        z,t = sample_flow(x)
        self.assertEqual(len(z),7)
        torch.testing.assert_close(z[:3],x[:3])
        self.assertTrue(t[:3].eq(0).all())
        u = torch.tensor([.01,.05,.7,1.])[:,None,None,None]
        eps = torch.randn_like(x)
        z[3:] = torch.lerp(x,eps,u)
        t[3:] = u.flatten()
        v = torch.randn_like(z)
        truth = (((v[3:]-(eps-x))*u/u.clamp_min(.05))**2).flatten(1).mean(1)
        torch.testing.assert_close(flow_loss(x,z,t,v),truth,rtol=1e-5,atol=1e-5)

    def test_fixture(self):
        images,K,C,sec = fixture(256)
        self.assertEqual(images.shape,(8,256,256,3))
        self.assertTrue(np.array_equal(C[:4],C[4:]))
        self.assertEqual(sec.tolist(),[0.]*4+[1.5]*4)
        mask = images[:,:,:,0]>215
        center = lambda i: np.argwhere(mask[i]).mean(0)[::-1]
        np.testing.assert_allclose(center(3)-center(2), [-56.32,0],atol=.75)
        np.testing.assert_allclose(center(6)-center(2), [0,88.15],atol=.75)
        rgb = torch.from_numpy(images).permute(0,3,1,2)
        data = (rgb,torch.tensor(K),torch.tensor(C),torch.tensor(sec))
        co,si,qi,kt,allow,n = make_geom(data,[0,1,2,7],True)
        self.assertEqual(n,64)
        self.assertEqual(tuple(allow.shape),(448,448))
        self.assertEqual(tuple(co.shape),(1,448,1,54))
        self.assertTrue(torch.equal(qi[:192],qi[192:384]))
        self.assertEqual(tuple(kt.shape),(448,4,4))
        # Wan2.2 maps each DiT token to a 32-pixel image patch.
        center_px = torch.tensor([16.,16.,1.])
        ray = torch.linalg.solve(data[1][0],center_px)
        ray = ray / torch.linalg.vector_norm(ray)
        torch.testing.assert_close(kt[0,2,:3],ray)

    def test_large_timestamps(self):
        _,K,C,sec = fixture(128)
        K, C, sec = (torch.tensor(a[[0,6]]) for a in (K,C,sec))
        origin = conditions(K,C,sec,(4,4),True)
        shifted = conditions(K,C,sec + 1_800_000_000,(4,4),True)
        torch.testing.assert_close(origin[0],shifted[0])
        torch.testing.assert_close(origin[1],shifted[1])

    def test_tiny_wan(self):
        from diffusers import WanTransformer3DModel
        torch.manual_seed(7)
        torch.set_num_threads(2)
        size = 128
        _,K,C,sec = fixture(size)
        data = (torch.zeros(8,3,size,size),torch.tensor(K),torch.tensor(C),torch.tensor(sec))
        ids = [0,1,2,7]
        latent_side = size // VAE_SPATIAL_STRIDE
        latent = torch.randn(8,LATENT_CHANNELS,latent_side,latent_side)
        for head in ("direct","velocity"):
            tiny = WanTransformer3DModel(num_attention_heads=2, attention_head_dim=128, num_layers=2,
                    patch_size=DIT_PATCH_SIZE, in_channels=LATENT_CHANNELS,
                    out_channels=LATENT_CHANNELS, text_dim=32,ffn_dim=384,
                    freq_dim=64,rope_max_seq_len=128)
            args = SimpleNamespace(head=head, no_checkpoint=False, rank=4)
            model = OverfitModel(args,wan=tiny)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
            geo = make_geom(data,ids,True)
            seen = set()
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                z,t = sample_flow(latent[ids])
                pred = model(z,t,geo)
                self.assertEqual(tuple(pred.shape),tuple(z.shape))
                loss = flow_loss(latent[ids],z,t,pred,model.direct).mean()
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for name,p in model.named_parameters():
                    if not p.requires_grad:
                        self.assertIsNone(p.grad)
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all())
                        if p.grad.abs().max()>0:
                            seen.add(name)
                opt.step()
            for part in (".up.",".down."):
                self.assertTrue(any(part in k and ".attn1." in k for k in seen))
            if head == "direct":
                self.assertIn("xhead.weight",seen)
            model.eval()
            audit = leak_check(model,data,latent,ids,tol=.002)
            self.assertEqual(len(audit),4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
