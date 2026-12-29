# SPDX-License-Identifier: Apache-2.0
"""Offline inference checks. Run with the inference dependencies installed."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from inference import main, parse_args, pending_cases, trajectories


class CommandTests(unittest.TestCase):
    def test_demo_and_order(self):
        args = parse_args(
            [
                "--image",
                "assets/case-011.jpg",
                "--prompts",
                "examples/kitten.json",
                "--output",
                "predictions/test-nonexistent",
            ]
        )
        self.assertEqual(trajectories(args)[0][1], json.loads(Path("examples/kitten.json").read_text()))
        self.assertEqual((args.seed, args.steps, args.guidance), (42, 40, 3.0))
        args = parse_args(
            [
                "--image",
                "assets/case-011.jpg",
                "--prompt",
                "first",
                "--prompt",
                "second",
                "--output",
                "predictions/test-nonexistent",
            ]
        )
        self.assertEqual(args.prompt, ["first", "second"])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            argv = ["--step-wise", "--output", folder]
            path = Path(folder, "case-000")
            cases = [(None, ["first", "second"], path)]
            self.assertEqual(pending_cases(parse_args(argv), cases), cases)
            path.mkdir()
            for i in (1, 2):
                Image.new("RGB", (2, 2)).save(path / f"{i}.png")
            self.assertEqual(pending_cases(parse_args(argv + ["--resume"]), cases), [])
            with self.assertRaises(ValueError):
                pending_cases(parse_args(argv + ["--resume", "--variant", "short"]), cases)
            (path / "1.png").write_bytes(b"partial")
            with self.assertRaises(OSError):
                pending_cases(parse_args(argv + ["--resume"]), cases)

    def test_interrupted_trajectory(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            argv = ["inference.py", "--step-wise", "--output", folder, "--limit", "1"]
            demo = [("assets/case-011.jpg", ["a", "b"], output / "case-000")]
            fake = Mock()
            run = fake.MTEditPipeline.return_value.edit
            with (
                patch.dict(sys.modules, {"mtedit_pipeline": fake}),
                patch("inference.trajectories", return_value=demo),
                patch.object(sys, "argv", argv),
            ):
                run.return_value = [Image.new("RGB", (2, 2))]
                with self.assertRaises(ValueError):
                    main()
                self.assertFalse(demo[0][2].exists())
                argv.append("--resume")
                run.return_value = [Image.new("RGB", (2, 2)) for _ in range(2)]
                main()
                self.assertTrue((demo[0][2] / "2.png").is_file())
                main()
                self.assertEqual(run.call_count, 2)

    def test_reject_ambiguous_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            args = ["--output", folder]
            for invalid in (
                ["--image", "assets/case-011.jpg", "--prompt", " "],
                ["--step-wise", "--prompt", "hello"],
                ["--step-wise", "--limit", "0"],
                ["--step-wise", "--offline"],
                ["--step-wise", "--guidance", "nan"],
            ):
                with (
                    self.subTest(invalid=invalid),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse_args(args + invalid)
            Path(folder, "1.png").touch()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(args + ["--step-wise"])


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all(find_spec(name) for name in ("torch", "diffusers", "transformers")):
            raise unittest.SkipTest("Install requirements-inference.txt for tensor tests")
        import torch

        from mtedit_pipeline import MTEditPipeline

        cls.torch = torch
        cls.pipe = MTEditPipeline.__new__(MTEditPipeline)
        cls.pipe.device = torch.device("cpu")

    def test_grid_and_latents(self):
        from mtedit_pipeline import _pack, _schedule, _unpack, prepare_image

        torch = self.torch
        with Image.open("assets/case-011.jpg") as im:
            self.assertEqual(prepare_image(im).shape, (1, 3, 1, 832, 1248))
        x = torch.randn(1, 16, 1, 8, 6)
        self.assertTrue(torch.equal(_unpack(_pack(x)), x))
        schedule = _schedule(40, self.pipe.device)
        self.assertEqual(len(schedule), 41)
        self.assertEqual(schedule[[0, 20, 40]].tolist(), [1.0, 0.75, 0.0])
        self.assertTrue((schedule[:-1] > schedule[1:]).all())

    def test_cache_updates_only_on_clean_inputs(self):
        from diffusers import QwenImageTransformer2DModel

        from mtedit_attention import History, HistoryAttention, position_frequencies

        torch = self.torch
        torch.manual_seed(42)
        pipe = self.pipe
        axes = (4, 6, 6)
        pipe.dit = QwenImageTransformer2DModel(
            in_channels=16,
            out_channels=4,
            num_layers=2,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=32,
            axes_dims_rope=axes,
            zero_cond_t=True,
        ).eval()
        for i, block in enumerate(pipe.dit.transformer_blocks):
            block.attn.set_processor(HistoryAttention(i))
        history = History(2, 0)
        x = torch.randn(1, 16, 1, 2, 3)
        text = torch.randn(1, 4, 32)
        zero = torch.zeros(1)
        ref = position_frequencies(2, 3, 0, 0, axes, pipe.device)
        first = position_frequencies(2, 3, 1, 4, axes, pipe.device)
        second = position_frequencies(2, 3, 6, 4, axes, pipe.device)
        with torch.inference_mode():
            pipe._forward(x, text[:, :0], zero, ref, history, write=True)
            other = history.fork()
            v = pipe._forward(x, text, zero + 0.5, first, history)
            self.assertEqual(v.shape, x.shape)
            self.assertTrue(torch.isfinite(v).all())
            self.assertEqual(sum(k.size(1) for k, _ in history.layers[0]), 6)
            pipe._forward(x, text, zero, first, history, write=True)
            self.assertEqual(sum(k.size(1) for k, _ in history.layers[0]), 16)
            self.assertEqual(sum(k.size(1) for k, _ in other.layers[0]), 6)
            self.assertIs(history.layers[0][0], other.layers[0][0])
            self.assertTrue(torch.equal(history.layers[0][0][0], other.layers[0][0][0]))
            full = pipe._forward(x, text, zero + 0.5, second, history)
            partial = pipe._forward(x, text, zero + 0.5, second, other)
            self.assertFalse(torch.equal(full, partial))


if __name__ == "__main__":
    unittest.main()
