"""Standalone offline checks. No model downloads, GPU or judge required."""

import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import mtedit
import mtedit_vision as vision


class MetricTests(unittest.TestCase):
    def test_unmatched_pairs(self):
        rows = {"a": [None] * 8, "b": [1.0, 2.0] + [None] * 6}
        result = vision.summarize({"Pixel": rows})
        self.assertEqual(result["Pixel"], 1.5)
        self.assertEqual(result["Pixel_pairs"], 2)
        self.assertIsNone(result["Pixel_by_turn"][3])
        self.assertIsNone(vision.summarize({"Pixel": {"a": rows["a"]}})["Pixel"])
        vision.validate("Pixel", [(None, 0), (1.2, 1)] * 4)
        for invalid in [(None, 1), (0, 0), (-1, 4), (float("nan"), 200)]:
            with self.assertRaises(ValueError):
                vision.validate("Pixel", [invalid] * 8)

    def test_cli_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            case = dict(
                id="case-000", seed=base / "seed.png",
                instructions=["detailed"] * 8, short_instructions=["short"] * 8,
            )
            folder = base / case["id"]
            folder.mkdir()
            Image.new("RGB", (40, 40), "white").save(case["seed"])
            for i in range(8):
                (folder / f"{i + 1}.png").write_bytes(case["seed"].read_bytes())
            args = Namespace(
                outputs=base, editor=None, models=base, check=False, command="eval", variant="detailed"
            )

            def stub(runs, root, work, metrics):
                self.assertEqual(runs[0][1], case["seed"])
                self.assertEqual(len(runs[0][2]), 8)
                r = {}
                if "drs" in metrics:
                    r["DRS"] = {"case-000": [4] * 8}
                if "pixel" in metrics:
                    r["Pixel"] = {"case-000": [1, None] * 4}
                return vision.summarize(r), {}

            for mode, requested in mtedit.METRICS_BY_MODE.items():
                args.metrics = mode
                with (
                    self.subTest(mode=mode),
                    patch.object(vision, "score", side_effect=stub) as local,
                    patch.object(
                        mtedit, "judge", side_effect=[8, 9, 5, 10] + [10] * 12
                    ) as judge,
                    patch.object(mtedit, "load_rgb", return_value=0),
                    patch.object(mtedit, "pixel_mae", return_value=(0, 0)),
                    patch.object(mtedit, "image_url", return_value="fixture"),
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(io.StringIO()),
                ):
                    mtedit.evaluate(args, [case])
                    self.assertEqual(
                        judge.call_count, 16 if "judge" in requested else 0
                    )
                    self.assertEqual(
                        local.call_count, int(bool(requested & {"drs", "pixel"}))
                    )
                    prefix = "mtedit" if mode == "judge" else mode
                    dest = base if mode == "mae" else base / ".mtedit" / mtedit.PROTOCOL
                    data = json.loads((dest / f"{prefix}-1.json").read_text())
                    self.assertEqual(data["pairs"], 8)
                    self.assertEqual(data["variant"], "detailed")
                    for i, call in enumerate(judge.call_args_list):
                        self.assertEqual(call.args[2], ["short"] * (i // 2 + 1))
                    for key, label in [
                        ("drs", "DRS"),
                        ("pixel", "Pixel"),
                        ("mae", "mae"),
                        ("judge", "IF"),
                        ("judge", "CC"),
                    ]:
                        self.assertEqual(label in data, key in requested)
                    if "judge" in requested:
                        self.assertEqual(data["IF"], 13 / 8)
                        self.assertEqual(data["CC"], 19 / 8)
                        self.assertEqual(data["raw"]["case-000"][-1], [10, 10])
                    if "drs" in requested:
                        self.assertEqual(data["DRS"], 4)
                    if "pixel" in requested:
                        self.assertEqual(data["Pixel_pairs"], 4)


if __name__ == "__main__":
    unittest.main()
