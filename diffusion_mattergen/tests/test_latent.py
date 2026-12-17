"""Unit tests for src/latent (CPU). Run from diffusion_mattergen/:

    python tests/test_latent.py -v   (python -m unittest tests.* picks up another tests package in the adit env)

The partial-initialization test needs the joint checkpoint; set ZQX_JOINT_CKPT or it is skipped.
"""

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data.scripts import CrystalDataset, collate_crystals  # noqa: E402
from src.diffusion.corruption import LatticeCorruption, PositionCorruption  # noqa: E402
from src.diffusion.sampling.pc_sampler import Sampler  # noqa: E402
from src.diffusion.scheduler import LatticeVPScheduler, PositionVEScheduler  # noqa: E402
from src.latent import (CosineLatentSchedule, FrozenTypeVAE, LatentDenoiser,  # noqa: E402
                        LatentJointDiffusion, LatentJointLoss)
from src.latent.sampling import (LatentTypePredictor, build_latent_sampler, finalize_state,  # noqa: E402
                                 sample_latent_prior)

CACHE = ROOT / "data_cache" / "mp_20_mattergen"
VAE = dict(vae_state="weights/type_vae_d8/vae_state.pt", latent_stats="weights/type_vae_d8/latent_stats_diffcsp.pt")
DENSITY = 0.057714518159627914
ALLOWED = tuple(z for z in range(1, 84) if z not in {2, 10, 18, 36, 43, 54, 61})


def build_model(hidden_dim=64, num_layers=1, num_radial=32):
    return LatentJointDiffusion(
        LatentDenoiser(latent_dim=8, hidden_dim=hidden_dim, num_radial=num_radial, num_layers=num_layers,
                       atom_types=100, num_spherical=7, use_triplets=True),
        PositionCorruption(PositionVEScheduler(0.01, 5.0)),
        LatticeCorruption(LatticeVPScheduler(DENSITY, 0.1, 20.0, 0.25)),
        FrozenTypeVAE(**VAE),
        CosineLatentSchedule(),
        loss_fn=LatentJointLoss(type_weight=0.25),
    )


def first_batch(n=4):
    with CrystalDataset(CACHE, split="val") as dataset:
        return collate_crystals([dataset[i] for i in range(n)])


class TestTypeVAE(unittest.TestCase):
    def test_roundtrip_all_training_elements(self):
        vae = FrozenTypeVAE(**VAE)
        numbers = torch.tensor(np.unique(np.load(CACHE / "train" / "atomic_numbers.npy")), dtype=torch.long)
        self.assertEqual(len(numbers), 88)
        self.assertTrue(torch.equal(vae.decode(vae.encode_std(numbers)), numbers))

    def test_whitelist_and_frozen(self):
        vae = FrozenTypeVAE(**VAE)
        decoded = vae.decode(torch.randn(500, 8) * 3, ALLOWED)
        self.assertTrue(set(decoded.tolist()) <= set(ALLOWED))
        self.assertFalse(any(p.requires_grad for p in vae.parameters()))
        vae.train()
        self.assertFalse(vae.training)


class TestSchedule(unittest.TestCase):
    def test_endpoints_and_monotone(self):
        s = CosineLatentSchedule()
        a = s.alpha_bar(torch.linspace(0, 1, 101, dtype=torch.float64))
        self.assertAlmostEqual(a[0].item(), 1.0, places=6)
        self.assertLess(a[-1].item(), 1e-6)
        self.assertTrue(torch.all(a[1:] <= a[:-1]))

    def test_exact_eps_recovers_z0_at_last_step(self):
        s = CosineLatentSchedule()
        z0, eps = torch.randn(5, 8, dtype=torch.float64), torch.randn(5, 8, dtype=torch.float64)
        t = torch.full((1,), 0.3, dtype=torch.float64)
        ab = s.alpha_bar(t)
        zt = ab.sqrt() * z0 + (1 - ab).sqrt() * eps
        sample, mean = LatentTypePredictor(s).latent_predict(zt, eps, t, torch.zeros_like(t),
                                                            torch.zeros(5, dtype=torch.long))
        self.assertTrue(torch.allclose(mean, z0, atol=1e-9))
        self.assertTrue(torch.equal(sample, mean))


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = build_model()
        self.batch = first_batch()

    def test_no_element_leak(self):
        noisy, info = self.model.q_sample(self.batch, 0.5)
        self.assertTrue(torch.all(noisy["atomic_numbers"] == 1))
        t = info["t_graph"]
        out1 = self.model.predict(noisy, t)
        swapped = {**noisy, "atomic_numbers": torch.randint(1, 101, noisy["atomic_numbers"].shape)}
        out2 = self.model.predict(swapped, t)
        for key in ("eps", "coord_score_times_std", "lattice_score_times_std"):
            self.assertTrue(torch.equal(out1[key], out2[key]), key)

    def test_loss_backward(self):
        loss, metrics = self.model.compute_loss(self.batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(metrics), {"loss_coord", "loss_lattice", "loss_atom"})
        loss.backward()
        den = self.model.denoiser
        self.assertGreater(den.eps_head.weight.grad.abs().sum().item(), 0)
        self.assertGreater(den.latent_in.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.model.type_vae.parameters()))

    def test_fixed_noise_is_deterministic(self):
        b, n = self.batch["lattice"].shape[0], self.batch["frac_coords"].shape[0]
        g = torch.Generator().manual_seed(3)
        noise = {"latent": torch.randn(n, 8, generator=g), "position": torch.randn(n, 3, generator=g),
                 "lattice": torch.randn(b, 3, 3, generator=g)}
        t = torch.full((b,), 0.4)
        self.model.eval()
        l1, _ = self.model.compute_loss(self.batch, t=t, noise=noise)
        l2, _ = self.model.compute_loss(self.batch, t=t, noise=noise)
        self.assertEqual(l1.item(), l2.item())

    def test_short_sampling_produces_structures(self):
        self.model.eval()
        num_atoms = torch.tensor([3, 5])
        state = sample_latent_prior(self.model, num_atoms)
        _, mean_state = build_latent_sampler(self.model, num_steps=3).sample(self.model, state)
        final = finalize_state(self.model, mean_state, ALLOWED)
        self.assertTrue(set(final["atomic_numbers"].tolist()) <= set(ALLOWED))
        self.assertEqual(len(Sampler.to_structures(final)), 2)


@unittest.skipUnless(os.environ.get("ZQX_JOINT_CKPT"), "set ZQX_JOINT_CKPT to the joint checkpoint")
class TestInitFromJoint(unittest.TestCase):
    def test_partial_load(self):
        from src.latent.init_from_joint import EXPECTED_NEW, init_latent_from_joint
        path = os.environ["ZQX_JOINT_CKPT"]
        model = build_model(hidden_dim=512, num_layers=4, num_radial=128)
        report = init_latent_from_joint(model, path, cache_dir=CACHE)
        source = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
        for key, value in model.denoiser.state_dict().items():
            if key not in EXPECTED_NEW:
                self.assertTrue(torch.equal(value, source["denoiser." + key]), key)
        self.assertEqual(report["warm_start_elements"], 88)
        self.assertGreater(report["warm_start_weighted_r2"], 0.0)
        print("init report:", report)



class TestClippedLatentStep(unittest.TestCase):
    def test_wide_box_matches_eps_form_and_box_bounds_first_step(self):
        from src.latent.schedule import CosineLatentSchedule
        torch.manual_seed(0)
        sch = CosineLatentSchedule()
        z, eps = torch.randn(6, 8), torch.randn(6, 8)
        batch = torch.tensor([0, 0, 1, 1, 2, 2])
        t, s = torch.full((3,), 0.5), torch.full((3,), 0.499)
        wide = (torch.full((8,), -1e6), torch.full((8,), 1e6))
        _, m_eps = LatentTypePredictor(sch).latent_predict(z, eps, t, s, batch, noise=torch.zeros_like(z))
        _, m_box = LatentTypePredictor(sch, wide).latent_predict(z, eps, t, s, batch, noise=torch.zeros_like(z))
        self.assertTrue(torch.allclose(m_eps, m_box, atol=1e-4))
        # first step from t = 1 with a wrong eps: the eps form amplifies, the clipped form stays in the box
        t1, s1 = torch.ones(3), torch.full((3,), 0.999)
        bad = z + 1.0
        _, m_eps = LatentTypePredictor(sch).latent_predict(z, bad, t1, s1, batch, noise=torch.zeros_like(z))
        box = (torch.full((8,), -3.0), torch.full((8,), 3.0))
        _, m_box = LatentTypePredictor(sch, box).latent_predict(z, bad, t1, s1, batch, noise=torch.zeros_like(z))
        self.assertGreater(m_eps.abs().max().item(), 10.0)
        self.assertLessEqual(m_box.abs().max().item(), 3.0 + 1e-6)

if __name__ == "__main__":
    unittest.main()
