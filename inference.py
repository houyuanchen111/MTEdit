# SPDX-License-Identifier: Apache-2.0
"""Run Qwen-Image-Edit-MT on one image or the Step-wise Sub-bench."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from contextlib import nullcontext
from pathlib import Path

from PIL import Image


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Starting image")
    source.add_argument("--step-wise", action="store_true", help="Generate MTEdit-Bench predictions")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", action="append", help="One edit. Repeat in order for more turns")
    prompts.add_argument("--prompts", type=Path, help="UTF-8 JSON array of instruction strings")
    parser.add_argument(
        "--output",
        "--outputs",
        type=Path,
        required=True,
        help="Output directory (new or empty unless resuming)",
    )
    parser.add_argument("--model", help="Local MTEdit model folder or Hub ID")
    parser.add_argument("--base", help="Local Qwen-Image-Edit-2511 folder or Hub ID")
    parser.add_argument("--offline", action="store_true", help="Use local files and the Hub cache only")
    parser.add_argument(
        "--cache", choices=["auto", "cpu", "cuda"], default="auto", help="KV cache device"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=40, help="Euler steps per edit")
    parser.add_argument("--guidance", type=float, default=3.0)
    bench = parser.add_argument_group("Step-wise only")
    bench.add_argument(
        "--resume", action="store_true", help="Reuse complete cases with matching settings"
    )
    bench.add_argument("--data", type=Path, help="MTEdit-Bench root containing benchmark/step_wise/")
    bench.add_argument("--variant", choices=["detailed", "short"], help="Default: detailed")
    bench.add_argument("--limit", type=int, help="Generate only the first N cases (default: all 100)")
    args = parser.parse_args(argv)
    if args.steps < 1 or not math.isfinite(args.guidance) or args.guidance < 1:
        parser.error("--steps must be positive and --guidance must be finite and at least 1")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be between 0 and 2^63 - 1")
    if args.resume and not args.step_wise:
        parser.error("--resume requires --step-wise")
    if (
        not args.resume
        and args.output.exists()
        and (not args.output.is_dir() or any(args.output.iterdir()))
    ):
        parser.error("Use a new or empty --output directory to avoid mixing runs.")
    if args.step_wise:
        if args.prompt or args.prompts:
            parser.error("--step-wise reads instructions from the benchmark")
        if args.limit is not None and not 1 <= args.limit <= 100:
            parser.error("--limit must be between 1 and 100")
        if args.offline and args.data is None:
            parser.error("For an offline benchmark run, provide --data PATH_TO_DATASET")
        args.variant = args.variant or "detailed"
    else:
        if args.data or args.limit is not None or args.variant:
            parser.error("--data, --limit and --variant require --step-wise")
        if not args.image.is_file():
            parser.error("Input image does not exist")
        try:
            with Image.open(args.image) as image:
                image.verify()
            if args.prompts:
                args.prompt = json.loads(args.prompts.read_text(encoding="utf-8"))
        except (OSError, ValueError, SyntaxError) as exc:
            parser.error(str(exc))
        if (
            not isinstance(args.prompt, list)
            or not args.prompt
            or any(not isinstance(p, str) or not p.strip() for p in args.prompt)
        ):
            parser.error("Pass --prompt for each turn or --prompts with a nonempty JSON list of strings")
    return args


def trajectories(args):
    if not args.step_wise:
        return [(args.image, args.prompt, args.output)]
    from mtedit import dataset

    cases = dataset(argparse.Namespace(data=args.data, hf_repo=None, limit=args.limit))
    key = "instructions" if args.variant == "detailed" else "short_instructions"
    return [(case["seed"], case[key], args.output / case["id"]) for case in cases]


def pending_cases(args, cases):
    """Keep a completed trajectory intact. Do not store local paths or prompt text."""
    state = args.output / ".mtedit"

    def identity(source):
        if source and Path(source).expanduser().is_dir():
            return str(Path(source).expanduser().resolve())
        return source

    sources = json.dumps([identity(args.model), identity(args.base)])
    settings = {
        "variant": args.variant,
        "seed": args.seed,
        "steps": args.steps,
        "guidance": args.guidance,
        "sources_sha256": hashlib.sha256(sources.encode()).hexdigest(),
    }
    if args.resume:
        meta = state / "generation.json"
        if not meta.is_file() or json.loads(meta.read_text()) != settings:
            raise ValueError("Generation settings differ or are missing. Use a new output directory.")
        if (state / "variant").read_text().strip() != args.variant:
            raise ValueError("Prompt variant mismatch.")
    else:
        state.mkdir(parents=True, exist_ok=False)
        (state / "generation.json").write_text(json.dumps(settings, indent=2) + "\n")
        (state / "variant").write_text(args.variant + "\n")
    todo = []
    for source, instructions, directory in cases:
        if not directory.exists():
            todo.append((source, instructions, directory))
            continue
        for turn in range(1, len(instructions) + 1):
            try:
                with Image.open(directory / f"{turn}.png") as image:
                    image.verify()
            except (OSError, SyntaxError) as error:
                raise OSError(
                    f"Incomplete or damaged case: {directory}. Move it aside before resuming."
                ) from error
    return todo


def main():
    args = parse_args()
    cases = trajectories(args)
    if args.step_wise:
        cases = pending_cases(args, cases)
        if not cases:
            print("All requested cases are complete.")
            return
    try:
        from mtedit_pipeline import BASE_ID, MODEL_ID, MTEditPipeline
    except ModuleNotFoundError as error:
        raise SystemExit(
            f"Missing {error.name}. Install the inference dependencies with "
            "python -m pip install -r requirements-inference.txt"
        ) from error

    pipe = MTEditPipeline(args.model or MODEL_ID, args.base or BASE_ID, offline=args.offline)
    for i, (source, instructions, directory) in enumerate(cases, 1):
        print(f"Image {i}/{len(cases)} · seed {args.seed} · {args.steps} steps · CFG {args.guidance:g}")
        # A benchmark case becomes visible only once all its turns have finished.
        if args.step_wise:
            destination = tempfile.TemporaryDirectory(dir=args.output / ".mtedit")
        else:
            directory.mkdir(exist_ok=True, parents=True)
            destination = nullcontext(directory)
        with destination as folder, Image.open(source) as image:
            target = Path(folder)
            images = pipe.edit(
                image,
                instructions,
                seed=args.seed,
                steps=args.steps,
                guidance=args.guidance,
                cache=args.cache,
            )
            for turn, result in zip(range(1, len(instructions) + 1), images, strict=True):
                path = target / f"{turn}.png"
                with path.open("xb") as handle:
                    result.save(handle, format="PNG")
                if not args.step_wise:
                    print(f"Saved {path}", flush=True)
            if args.step_wise:
                target.rename(directory)
                print(f"Saved {directory}", flush=True)


if __name__ == "__main__":
    main()
