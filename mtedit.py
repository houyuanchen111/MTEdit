# /// script
# requires-python = ">=3.10"
# dependencies = ["Pillow>=10", "numpy>=1.23", "huggingface-hub>=0.25"]
# ///
"""MTEdit Step-wise Sub-bench. Run without arguments to replay the leaderboard."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import fmean

if __package__:
    from .mtedit_core import (
        METRICS,
        PROTOCOL,
        canvas_size,
        digest,
        image_url,
        judge,
        load_rgb,
        normalized,
        pixel_mae,
        protocol_info,
        valid,
        write_json,
    )
else:
    from mtedit_core import (
        METRICS,
        PROTOCOL,
        canvas_size,
        digest,
        image_url,
        judge,
        load_rgb,
        normalized,
        pixel_mae,
        protocol_info,
        valid,
        write_json,
    )

ROOT = Path(__file__).resolve().parent


def cascade(turns: list) -> list:
    failed = False
    result = []
    for instruction, consistency, *extra in turns:
        if not (valid(instruction) and valid(consistency)):
            raise ValueError("Expected two numeric scores in [0, 10]")
        pair = [0, 0] if failed else [instruction, consistency]
        result.append(pair + extra)
        failed |= min(instruction, consistency) < 6
    return result


def leaderboard() -> str:
    models = json.loads((ROOT / "scores.json").read_text())
    rows = []
    ids = list(next(iter(models.values())))
    for name, cases in models.items():
        if (
            list(cases) != ids
            or len(ids) != 100
            or any(len(v) != 8 for v in cases.values())
        ):
            raise ValueError(f"Incomplete or misaligned cohort for {name}")
        turns = [t for case in cases.values() for t in cascade(case)]
        instruction, consistency, quality, pixel = zip(*turns, strict=True)
        distances = [p for p in pixel if p is not None]
        if not all(math.isfinite(v) for v in (*quality, *distances)):
            raise ValueError(name)
        rows.append(
            (
                name,
                fmean(instruction),
                fmean(consistency),
                fmean(quality),
                fmean(distances),
                len(distances),
            )
        )
    lines = [
        "| Rank | Model | IF ↑ | CC ↑ | DRS ↑ | Displacement (px) | Pairs |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ]
    for i, (name, a, b, q, p, n) in enumerate(sorted(rows, key=lambda r: -r[1]), 1):
        lines.append(
            f"| {i} | {name} | {a:.3f} | {b:.3f} | {q:.3f} | {p:.2f} | {n}/800 |"
        )
    return "\n".join(lines)


def mae_leaderboard() -> str:
    """Compare archived MAE runs on complete cases shared by every method."""
    models = json.loads((ROOT / "mae.json").read_text())
    ids = list(json.loads((ROOT / "grids.json").read_text()))
    for name, cases in models.items():
        if set(cases) != set(ids) or any(len(v) != 8 for v in cases.values()):
            raise ValueError(f"Incomplete or misaligned cohort for {name}")
        for turns in cases.values():
            for pair in turns:
                if pair is not None and (
                    len(pair) != 2 or not all(0 <= v <= 255 for v in pair)
                ):
                    raise ValueError(f"Invalid mae pair for {name}")
    shared = [
        key for key in ids if all(None not in cases[key] for cases in models.values())
    ]
    if not shared:
        raise ValueError("No complete cases shared across methods")
    lines = [
        f"Step-wise · archived MAE · {len(shared)} shared cases × 8 turns",
        "",
        "| Model | mae | mae_full | Available pairs |",
        "|:---|---:|---:|---:|",
    ]
    for name, cases in models.items():
        pairs = [pair for key in shared for pair in cases[key]]
        mae, full = map(fmean, zip(*pairs, strict=True))
        count = sum(p is not None for turns in cases.values() for p in turns)
        lines.append(f"| {name} | {mae:.3f} | {full:.3f} | {count}/{len(ids) * 8} |")
    return "\n".join(lines)


def dataset(args: argparse.Namespace) -> list:
    root = args.data or ROOT.parent / "hf"
    relative = Path("benchmark") / "step_wise"
    if args.hf_repo or (args.data is None and not (root / relative / "metadata.jsonl").exists()):
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                args.hf_repo or "houyuanchen/MTEdit-Bench",
                repo_type="dataset",
                allow_patterns=f"{relative.as_posix()}/*",
            )
        )
    base = root / relative
    if not (base / "metadata.jsonl").exists():
        raise SystemExit("Provide --data PATH_TO_DATASET or --hf-repo OWNER/DATASET")
    raw = (base / "metadata.jsonl").read_bytes()
    if digest(raw) != (ROOT / "metadata.sha256").read_text().strip():
        raise ValueError("Manifest checksum mismatch. Use the dataset with both Detailed and Short prompts.")
    cases = [json.loads(line) for line in raw.splitlines()]
    for case in cases:
        image = base / case["file_name"]
        if digest(image.read_bytes()) != case["sha256"]:
            raise ValueError(f"Seed checksum failed for {image}")
        case["seed"] = image
    return cases[: args.limit]


METRICS_BY_MODE = {
    "mae": {"mae"},
    "drs": {"drs"},
    "pixel": {"pixel"},
    "gpu": {"drs", "pixel"},
    "local": {"mae", "drs", "pixel"},
    "judge": {"mae", "judge"},
    "all": {"mae", "drs", "pixel", "judge"},
}


def write_report(path: Path, summary: dict, details: dict) -> None:
    write_json(path, {**summary, **details})
    print(f"Report: {path}", file=sys.stderr)
    print(json.dumps(summary, allow_nan=False))


def evaluate(args: argparse.Namespace, cases: list) -> None:
    field = "instructions" if args.variant == "detailed" else "short_instructions"
    marker = args.outputs / ".mtedit" / "variant"
    if marker.exists() and marker.read_text().strip() != args.variant:
        raise ValueError("Prompt variant mismatch. Use a separate --outputs directory for each variant.")
    if args.editor and not marker.exists():
        marker.parent.mkdir(parents=True, exist_ok=True)
        with marker.open("x") as f:
            print(args.variant, file=f)
    grids = json.loads((ROOT / "grids.json").read_text())
    metrics = METRICS_BY_MODE[args.metrics]
    compute_mae = "mae" in metrics and not args.check
    runs = []
    by_case = {}
    for case in cases:
        folder = args.outputs / case["id"]
        seed = case["seed"]
        size_wh = canvas_size(seed)
        previous = seed
        predictions = []
        scores = []
        size = tuple(grids[case["id"]])
        if compute_mae:
            prior_rgb = load_rgb(seed, size)
        for i, prompt in enumerate(case[field], 1):
            files = [folder / f"{i}.{ext}" for ext in ("png", "jpg", "jpeg", "webp")]
            existing = [p for p in files if p.exists()]
            if not existing and args.editor:
                folder.mkdir(parents=True, exist_ok=True)
                tmp = folder / f"{i}.partial.png"
                env = {k: v for k, v in os.environ.items() if k != "VLM_API_KEY"}
                command = (
                    [sys.executable, args.editor]
                    if args.editor.endswith(".py")
                    else [args.editor]
                )
                subprocess.run(
                    [*command, str(previous), prompt, str(tmp)], check=True, env=env
                )
                normalized(tmp, size_wh)
                tmp.replace(files[0])
                existing = [files[0]]
            if len(existing) != 1:
                raise ValueError(f"Expected one prediction for {folder}, turn {i}")
            previous = existing[0]
            if args.check:
                normalized(previous, size_wh)
            elif compute_mae:
                rgb = load_rgb(previous, size)
                scores.append(pixel_mae(prior_rgb, rgb))
                prior_rgb = rgb
            predictions.append(previous)
        by_case[case["id"]] = scores
        runs.append((case, folder, predictions))
    if args.check:
        print(f"Validated {len(runs) * 8} predictions")
        return
    reports = args.outputs / ".mtedit" / PROTOCOL
    report = {
        "cases": len(runs),
        "pairs": len(runs) * 8,
        "metrics": args.metrics,
        "protocol": PROTOCOL,
        "benchmark": "step_wise",
        "variant": args.variant,
        "judge_variant": "short",
        "metadata_sha256": (ROOT / "metadata.sha256").read_text().strip(),
    }
    details = {"canvas_size_wh": {c["id"]: canvas_size(c["seed"]) for c in cases}}
    if compute_mae:
        pairs = [pair for turns in by_case.values() for pair in turns]
        for j, metric in enumerate(("mae", "mae_full")):
            report[metric] = fmean(pair[j] for pair in pairs)
            report[metric + "_by_turn"] = [
                fmean(pair[j] for pair in turn)
                for turn in zip(*by_case.values(), strict=True)
            ]
        details["mae_by_case"] = by_case
    if args.metrics == "mae":
        write_report(args.outputs / f"mae-{len(runs)}.json", report, details)
        return
    if metrics & {"drs", "pixel"}:
        if __package__:
            from . import mtedit_vision as vision
        else:
            import mtedit_vision as vision
        summary, rows = vision.score(
            [(c, c["seed"], paths) for c, _, paths in runs],
            args.models,
            reports,
            metrics,
        )
        report.update(summary)
        details.update(rows)
        if "judge" not in metrics:
            write_report(reports / f"{args.metrics}-{len(runs)}.json", report, details)
            return

    raw = {}
    for case, folder, predictions in runs:
        cache = folder / ".mtedit" / PROTOCOL
        cache.mkdir(parents=True, exist_ok=True)
        size_wh = canvas_size(case["seed"])
        seed = previous = image_url(case["seed"], size_wh)
        turns = []
        for i, prediction in enumerate(predictions, 1):
            current = image_url(prediction, size_wh)
            history = case["short_instructions"][:i]
            turns.append(
                [
                    judge(m, [ref, current], history, cache / f"{i}-{m}.json")
                    for m, ref in zip(METRICS, (previous, seed))
                ]
            )
            previous = current
        raw[case["id"]] = turns
        print(f"{len(raw)}/{len(runs)} {case['id']}", flush=True)
    counted = [cascade(case) for case in raw.values()]
    a, b = zip(*(t for case in counted for t in case))
    for i, key in enumerate(("IF", "CC")):
        report[key + "_by_turn"] = [
            fmean(pair[i] for pair in turn) for turn in zip(*counted, strict=True)
        ]
    report.update(
        judge=os.getenv("VLM_MODEL", "qwen3.5-plus"),
        judge_seed=int(os.getenv("MTEDIT_JUDGE_SEED", "42")),
        IF=fmean(a),
        CC=fmean(b),
    )
    details["raw"] = raw
    details["evaluation"] = protocol_info()
    prefix = "all" if args.metrics == "all" else "mtedit"
    write_report(reports / f"{prefix}-{len(runs)}.json", report, details)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="board",
        choices=["board", "verify", "eval", "mae"],
        help="Replay both tables, verify data, evaluate predictions or score MAE locally",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="Local dataset root containing benchmark/step_wise/")
    source.add_argument("--hf-repo", help="Hugging Face dataset ID (default: houyuanchen/MTEdit-Bench when ../hf is unavailable)")
    parser.add_argument("--outputs", type=Path, default=Path("predictions"))
    parser.add_argument(
        "--variant", choices=("detailed", "short"), default="detailed",
        help="Generation prompts (default: detailed). IF and CC always use short prompts.",
    )
    parser.add_argument("--editor", help="Executable taking INPUT PROMPT OUTPUT")
    parser.add_argument(
        "--check", action="store_true", help="Validate only, without scoring"
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--metrics",
        choices=tuple(METRICS_BY_MODE),
        help="eval: judge (default, IF/CC + MAE), mae, drs, pixel, gpu (DRS + Pixel), local (MAE + GPU) or all (five metrics)",
    )
    parser.add_argument(
        "--models",
        type=Path,
        help="Directory prepared by mtedit_models.py (default: MTEDIT_MODELS or ~/.cache/mtedit/vision-v1)",
    )
    args = parser.parse_args()
    if args.metrics is not None and args.command != "eval":
        parser.error("Use eval --metrics MODE")
    args.metrics = args.metrics or ("mae" if args.command == "mae" else "judge")
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be 1 to 100")
    if args.command == "board":
        print("Step-wise v1.0 · archived scores\n")
        print(leaderboard())
        print()
        print(mae_leaderboard())
        return
    cases = dataset(args)
    print("Verified 100 seed images and 800 Detailed / Short prompt pairs")
    if args.command == "verify":
        return
    if (
        "judge" in METRICS_BY_MODE[args.metrics]
        and not args.check
        and not all(os.getenv(k) for k in ("VLM_BASE_URL", "VLM_API_KEY"))
    ):
        parser.error(
            "Set VLM_BASE_URL (including /v1) and VLM_API_KEY "
            "or use the mae command for local scoring"
        )
    if not args.check and METRICS_BY_MODE[args.metrics] & {"drs", "pixel"}:
        if __package__:
            from .mtedit_models import DEFAULT_DIR, model_signature
        else:
            from mtedit_models import DEFAULT_DIR, model_signature
        args.models = (args.models or DEFAULT_DIR).expanduser().resolve()
        try:
            model_signature(args.models, METRICS_BY_MODE[args.metrics])
            import torch
        except (ImportError, FileNotFoundError) as exc:
            parser.error(f"{exc}. See README.md for GPU requirements and weights.")
        if not torch.cuda.is_available():
            parser.error("DRS and Pixel require a CUDA GPU. Use mae for CPU scoring.")
    evaluate(args, cases)


if __name__ == "__main__":
    main()
