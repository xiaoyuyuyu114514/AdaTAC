"""Regression tests for current paper artifacts. Integration cases use local base files only."""

import os
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
import torch
from safetensors.torch import load_file
from adatac.artifacts import ROOT, select_weights, read_json
from adatac.evaluate import parser, run
from adatac.posttraining import PostTrained, head_folder, load_posttrained
from adatac.posttraining.mtlcc.scoring import EdgeCorrection, Branch
from adatac.posttraining.pastis.scoring import FastFusion
from scripts import check_current

CHECKPOINTS = Path(os.environ.get("ADATAC_CHECKPOINTS", ROOT / "checkpoints"))


class CurrentResults(unittest.TestCase):
    def test_reproduce_tables(self):
        with redirect_stdout(StringIO()):
            check_current.main()

    def test_parameters_and_order(self):
        rows = select_weights(["posttrained"])
        self.assertEqual(len(rows), 10)
        self.assertEqual(len(select_weights(["main", "posttrained"])), 10)
        for family in ["pastis", "mtlcc"]:
            sub = select_weights([family + ":posttrained"])
            spec = read_json(head_folder(family) / "manifest.json")
            self.assertEqual([r["id"] for r in sub], spec["base_checkpoints"])
            self.assertEqual([r["variant"] for r in sub], ["AdaTAC", "V2", "V5", "V3", "V4"])
            self.assertEqual(spec["seeds"], [1, 17, 93])
        p = head_folder("pastis")
        m = head_folder("mtlcc")
        FastFusion(3).load_state_dict(load_file(str(p / "reranker.safetensors")))
        torch.nn.ModuleList([EdgeCorrection() for _ in range(3)]).load_state_dict(
            load_file(str(m / "boundary.safetensors"))
        )
        Branch(3).load_state_dict(load_file(str(m / "fusion.safetensors")))
        self.assertEqual(load_file(str(m / "offsets.safetensors"))["coeff"].numel(), 17 * 17 * 7)

    def test_split_and_registry_guards(self):
        for args in (
            "pastis --split val --post-trained",
            "mtlcc --year 2017 --post-trained",
            "pastis --heads missing",
            "mtlcc --gap m04 --side 24",
            "pastis --batch-size 0",
        ):
            selection = parser().parse_args([*args.split(), "--data", "/not-an-input"])
            with self.subTest(choice=args), self.assertRaises(ValueError):
                run(selection)
        with self.assertRaises(ValueError):
            head_folder("france")
        with self.assertRaises(ValueError):
            load_posttrained("mtlcc", backend="cuda")
        with self.assertRaises(FileNotFoundError):
            head_folder("mtlcc", "_absent_head_files_")

    def test_inputs(self):
        stub = PostTrained("mtlcc", torch.nn.Identity())
        x = torch.zeros(1, 2, 13, 24, 24)
        t = torch.ones(1, 2, dtype=torch.long)
        with self.assertRaises(ValueError):
            stub(x, t, torch.zeros_like(t, dtype=torch.bool))
        with self.assertRaises(ValueError):
            stub(x, t, torch.ones_like(t))
        with self.assertRaises(ValueError):
            stub(x[:, :, :10], t)
        with self.assertRaises(ValueError):
            stub(x, t[:, :1])

    def test_candidates_and_missing_masks(self):
        for name, head in [("pastis", 19), ("mtlcc", 17)]:
            data = check_current.arrays(name + "_gap_counts.npz")
            self.assertEqual(data["cm"].shape[1:3], (2, head))
            support = data["cm"].sum(-1)
            self.assertTrue(np.all(support == support[0, 0]))
            keys = set(data["codes"])
            self.assertTrue({"full", "p50_r10", "start_01", "m09"}.issubset(keys))
            self.assertEqual(len(keys), len(data["codes"]))

    @torch.inference_mode()
    def exercise(self, ds, c, h):
        if not all(
            (CHECKPOINTS / r["file"]).exists() for r in select_weights([ds + ":posttrained"])
        ):
            self.skipTest(
                "Set ADATAC_CHECKPOINTS or fetch the five base checkpoints to run inference"
            )
        torch.set_num_threads(2)
        torch.manual_seed(13)
        model = load_posttrained(ds, CHECKPOINTS)
        x = torch.randn(1, 3, c, h, h)
        days = torch.tensor([[16, 110, 232]])
        mask = torch.tensor([[True, True, False]])
        label = model(x, days, mask)
        self.assertEqual(tuple(label.shape), (1, h, h))
        self.assertFalse(label.is_floating_point())
        self.assertTrue(((label >= 0) & (label < (20 if ds == "pastis" else 17))).all())
        x[:, 2] = 1000
        days[:, 2] = 277
        self.assertTrue(torch.equal(label, model(x, days, mask)))

    def test_pastis_cpu(self):
        self.exercise("pastis", 10, 128)

    def test_mtlcc_cpu(self):
        self.exercise("mtlcc", 13, 24)

    def test_mtlcc_extension_cpu(self):
        self.exercise("mtlcc", 13, 48)


if __name__ == "__main__":
    unittest.main()
