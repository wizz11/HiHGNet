import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from hihgnet.data import canonical_dataset, epoch_order, normalize, splits, train_rms, windows
from hihgnet.engine import mask_columns, scores
from hihgnet.explain import explain_subject, summarize
from hihgnet.model import HiHGNet, VARIANTS, objective


class TestHiHGNet(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)
        self.x = torch.randn(2, 9, 8, 512)
        self.h = torch.ones(2, 9, 8, 1)

    def test_paper_sizes(self):
        for n, train, inference in [(118, 150698, 78854), (90, 119114, 64294)]:
            model = HiHGNet(n)
            self.assertEqual(sum(p.numel() for p in model.parameters()), train)
            self.assertEqual(sum(p.numel() for k, p in model.named_parameters()
                                 if not k.startswith('aux_')), inference)

    def test_initial_identity_and_auxiliaries(self):
        trunk = HiHGNet(8, 'backbone', seed=0)(self.x, self.h)
        for variant in VARIANTS:
            model = HiHGNet(8, variant, seed=0)
            out = model(self.x, self.h, return_aux=True)
            self.assertTrue(torch.equal(out[0], trunk))
            self.assertEqual(out[1] is not None, variant in ('full', 'no_recurrence'))
            self.assertEqual(out[2] is not None, variant in ('full', 'no_hypergraph'))
            objective(out, torch.tensor([0, 1])).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_recurrence(self):
        for variant in VARIANTS:
            model = HiHGNet(8, variant)
            with torch.no_grad():
                if hasattr(model, 'hierarchy_L'):
                    model.hierarchy_L.normal_()
                a = model(self.x, self.h)
                b = model(self.x.flip(1), self.h.flip(1))
                self.assertEqual(torch.allclose(a, b, atol=1e-5), variant in ('backbone', 'no_recurrence'))

    def test_windows(self):
        x = np.random.default_rng(1).normal(size=(64, 8))
        fc, h = windows(x)
        self.assertEqual(fc.shape, (9, 8, 8))
        np.testing.assert_allclose(fc[-1], np.corrcoef(x[-48:], rowvar=False), atol=1e-6)
        self.assertTrue((h.sum(-1) > 0).all())
        fc_skip, h_skip = windows(x, build_hypergraph=False)
        np.testing.assert_array_equal(fc, fc_skip)
        np.testing.assert_array_equal(h_skip[0], np.eye(8, dtype=np.float32))
        const01 = x.copy()
        const01[:, 0] = 0.1  # non-zero float std artifact under IEEE-754
        with self.assertRaises(ValueError):
            windows(const01)

    def test_fold_scaling_and_mask(self):
        x = normalize(torch.eye(8).expand(2, 9, -1, -1))
        rms = train_rms(x, [0])
        x[1] = 1000
        self.assertEqual(train_rms(x, [0]), rms)
        self.assertAlmostEqual(rms, .125, places=6)
        masked = mask_columns(torch.ones_like(self.x), torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(masked, masked[:, :1, :1, :].expand_as(masked)))
        self.assertTrue((masked[..., 8:] == 1).all())

    def test_protocol(self):
        perm_unseeded = epoch_order(40, 1, 1)
        perm_seeded = epoch_order(40, 1, 1, seed=7)
        perm_alt = epoch_order(40, 1, 1, seed=42)
        self.assertEqual(sorted(perm_unseeded.tolist()), list(range(40)))
        self.assertEqual(perm_seeded.tolist(), epoch_order(40, 1, 1, seed=7).tolist())
        self.assertNotEqual(perm_seeded.tolist(), perm_alt.tolist())
        plans = list(splits(np.arange(40) % 2))
        for i, (train, val, test) in enumerate(plans):
            self.assertEqual(len(set(train) | set(val) | set(test)), 40)
            np.testing.assert_array_equal(val, plans[(i + 1) % 10][2])
        results = scores(torch.zeros(2, 2), np.array([0, 1]))
        self.assertEqual(results, {'ACC': 50., 'BACC': 50., 'AUC': 50.})

    def test_zero_ig(self):
        self.assertEqual(canonical_dataset('Cannabis'), 'cannabis')
        self.assertEqual(canonical_dataset('cobre'), 'COBRE')
        model = HiHGNet(8)
        fc = torch.eye(8).expand(9, -1, -1)
        ig, stats = explain_subject(model, fc, self.h[0], fc, 1., 'demo')
        self.assertEqual(ig.shape, (9, 28))
        self.assertTrue(stats['passed'] and np.all(ig == 0))
        self.assertEqual(stats['random_area'], 0.)

        # Non-trivial IG: verify non-zero attribution, completeness, and match against point-by-point loop.
        other = fc.clone()
        other[:, 0, 1] = other[:, 1, 0] = 0.6
        other[:, 2, 5] = other[:, 5, 2] = -0.45
        ig2, stats2 = explain_subject(model, other, self.h[0], fc, .125, 'demo2')
        self.assertTrue(stats2['passed'] and np.isfinite(ig2).all())
        self.assertGreater(float(np.abs(ig2).sum()), 1e-3)
        self.assertGreater(stats2['ranked_area'], stats2['random_area'])

        i, j = torch.triu_indices(8, 8, 1)
        origin, delta = fc.double()[:, i, j], (other.double() - fc.double())[:, i, j]
        steps = stats2['intervals']
        serial_grad = torch.zeros_like(origin)
        for s in range(steps + 1):
            e = (origin + (s / steps) * delta).requires_grad_(True)
            m = torch.eye(8, dtype=torch.float64).expand(9, -1, -1).clone()
            m[:, i, j] = m[:, j, i] = e
            out = model(normalize(m).unsqueeze(0) / .125, self.h[:1])[0]
            w = 0.5 if s in (0, steps) else 1.0
            serial_grad += w * torch.autograd.grad(out[1] - out[0], e)[0]
        np.testing.assert_allclose(ig2, (delta * serial_grad / steps).numpy(), rtol=1e-5, atol=1e-7)

        # Zero-mass summary should not emit spurious top-50 edges.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            labels = np.arange(20) % 2
            plans = list(splits(labels))
            for fold_idx, (_, val, _) in enumerate(plans, 1):
                rows = []
                for pos in range(len(val)):
                    np.save(out_dir / f'fold{fold_idx:02d}_val{pos:03d}.npy', np.zeros((9, 28)))
                    rows.append({'validation_position': pos, 'passed': True, 'ranked_area': 0., 'random_area': 0.})
                (out_dir / f'fold{fold_idx:02d}_ig.json').write_text(json.dumps(rows), encoding='utf8')
            summarize(torch.eye(8).expand(20, 9, -1, -1), labels, plans, out_dir)
            rep = json.loads((out_dir / 'attribution.json').read_text(encoding='utf8'))
            self.assertEqual(rep['top_edges'], [])
            self.assertEqual(rep['zero_mass'], 20)


if __name__ == '__main__':
    unittest.main()
