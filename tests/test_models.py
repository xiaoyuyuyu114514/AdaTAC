import unittest

import torch

from adatac import AdaTAC, VARIANTS
from adatac.artifacts import ROOT, ensemble_ids, read_json, select_weights
from adatac.inference import class_weights, combine, tiled_forward
from adatac.metrics import confusion, scores
from adatac.train import boundary_weights, scheduled_lr


class Networks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(3)

    @torch.inference_mode()
    def test_every_configuration(self):
        seen = set()
        for record in select_weights(["all"]):
            with self.subTest(name=record["id"]):
                settings = record["network"]
                group = (record["dataset"], record["variant"])
                if group in seen:
                    continue
                seen.add(group)
                net = AdaTAC(**settings).eval()
                self.assertEqual(sum(p.numel() for p in net.parameters()), record["parameters"])
                dates = torch.tensor([[12, 43, 58, 182]])
                x = torch.randn(1, 4, settings["in_channels"], 16, 16)
                y = net(x, dates)
                self.assertEqual(y.shape, (1, settings["classes"], 16, 16))
                self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(len(seen), 2 * len(VARIANTS))

    @torch.inference_mode()
    def test_mask_is_equivalent_to_removing_a_frame(self):
        net = AdaTAC().eval()
        days = torch.tensor([[90, 123, 158]])
        mask = torch.tensor([[True, False, True]])
        x = torch.randn(1, 3, 10, 16, 16)
        x[:, 1] = 1e5
        a = net(x, days, mask)
        b = net(x[:, [0, 2]], days[:, [0, 2]])
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        with self.assertRaises(ValueError):
            net(x, days, ~torch.ones_like(mask))

    def test_window_order_and_bounds(self):
        net = AdaTAC()
        with torch.no_grad():
            net.season_bias.uniform_(-9, 9)
        data = torch.randn(2, 7, 24, 16, 16)
        t = torch.linspace(16, 421, 7).expand(2, -1)
        align, width = net.window_parameters(data, t, torch.ones_like(t).bool())
        self.assertTrue((align[:, 1:] > align[:, :-1]).all())
        self.assertTrue(((width >= 15) & (width <= 45)).all())

    def test_tile_reassembly_and_gradients(self):
        x = torch.randn(2, 3, 10, 128, 128, requires_grad=True)
        days = torch.ones(2, 3)
        for side in (24, 32, 48, 64, 128):
            def first_frame(tile, dates, valid):
                return tile[:, 0]

            y = tiled_forward(first_frame, x, days, days.bool(), side)
            torch.testing.assert_close(y, x[:, 0], rtol=0, atol=0)
            gradient = torch.autograd.grad(y.sum(), x)[0][:, 0]
            self.assertTrue((gradient == 1).all())

    def test_votes_follow_validation(self):
        table = read_json(ROOT / "weights" / "ensembles.json")
        for dataset, settings in table.items():
            for key, value in settings["combinations"].items():
                w = value["weights"]
                scores_by_class = [settings["validation_iou_pct"][name] for name in w]
                est = class_weights(scores_by_class, settings["temperature"], dataset == "pastis")
                actual = torch.tensor(list(w.values()))
                torch.testing.assert_close(actual, est, rtol=0, atol=5e-7)
                self.assertEqual(len(ensemble_ids(dataset, key)), len(w))
                logits = torch.randn(len(w), 3, est.shape[1], 7, 7)
                expected = (logits.softmax(2) * actual[:, None, :, None, None]).sum(0)
                torch.testing.assert_close(combine(logits, actual, dataset), expected)
        self.assertEqual(len(ensemble_ids("pastis", "transfer")), 8)
        self.assertEqual(len(ensemble_ids("mtlcc", "transfer")), 9)

    def test_loss_and_score_conventions(self):
        y = torch.tensor([[[0, 0, 0, 0, 1, 19]]])
        self.assertEqual(boundary_weights(y).tolist(), [[[1, 1, 3, 3, 3, 0]]])
        cm = confusion(y, torch.tensor([[[0, 0, 1, 2, 1, 0]]]), 2)
        self.assertEqual(cm.tolist(), [[2, 1, 1], [0, 1, 0]])
        self.assertEqual(scores(cm)["valid_pixels"], 5)
        self.assertEqual(scores(cm)["miou_pct"], 50.)
        self.assertEqual(scheduled_lr(60), 1e-3)
        self.assertLess(scheduled_lr(61), scheduled_lr(60))
        self.assertAlmostEqual(scheduled_lr(100), 1e-4)


if __name__ == "__main__":
    unittest.main()
