from __future__ import annotations

import base64
import hashlib
import io
import math
import tempfile
import time
import urllib.error
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METRICS = ("instruction_following", "consistency")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def valid(score: float) -> bool:
    return type(score) in (int, float) and 0 <= score <= 10


def load_rgb(path: Path, size: tuple[int, int]):
    """Decode onto the case's fixed grid without rounding resized pixels to bytes."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        if rgb.size == size:
            return np.asarray(rgb, dtype=np.float32)
        channels = [
            np.asarray(band.convert("F").resize(size, Image.Resampling.LANCZOS))
            for band in rgb.split()
        ]
    pixels = np.stack(channels, axis=-1)
    return np.clip(pixels, 0, 255, out=pixels)


def pixel_mae(previous, current) -> tuple[float, float]:
    """Return P80 and full-frame MAE in RGB intensity units."""
    import numpy as np

    delta = np.abs(np.subtract(current, previous, dtype=np.float32))
    errors = delta.mean(axis=2).ravel()
    k = errors.size * 4 // 5
    if not k:
        raise ValueError("P80 requires at least two pixels")
    cutoff = np.partition(errors, k - 1)[k - 1]
    keep = errors < cutoff
    needed = k - np.count_nonzero(keep)
    keep[np.flatnonzero(errors == cutoff)[:needed]] = True
    return float(delta.reshape(-1, 3)[keep].mean()), float(delta.mean())


PROTOCOL = "mtedit-1mp-s16-v1"
TARGET_PIXELS = 1_000_000
STRIDE = 16


def canvas_size(seed: Path | io.BytesIO) -> tuple[int, int]:
    """Only the EXIF-corrected canonical source determines the evaluation grid."""
    from PIL import Image

    with Image.open(seed) as im:
        w, h = im.size
        if im.getexif().get(274) in (5, 6, 7, 8):
            w, h = h, w
    scale = math.sqrt(TARGET_PIXELS / (w * h))
    return tuple(max(STRIDE, round(v * scale / STRIDE) * STRIDE) for v in (w, h))


def normalized(path: Path, size: tuple[int, int]):
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    if rgb.size != size:
        rgb = rgb.resize(size, Image.Resampling.BICUBIC)
    rgb.info.clear()
    return rgb


def image_url(path: Path, size: tuple[int, int]) -> str:
    buf = io.BytesIO()
    normalized(path, size).save(buf, format="PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def protocol_info():
    return dict(protocol=PROTOCOL, target_pixels=TARGET_PIXELS, stride=STRIDE,
                canvas="canonical seed, RGB bicubic, no crop or padding",
                mae="fixed case grid, float32 Lanczos, P80",
                judge_model=os.getenv("VLM_MODEL", "qwen3.5-plus"),
                judge_seed=int(os.getenv("MTEDIT_JUDGE_SEED", "42")), temperature=0,
                prompts={p.name: digest(p.read_text().strip().encode())
                         for p in sorted((ROOT / "prompts").glob("*.md"))})


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def complete(system, content, cache, parse):
    """Cache only validated answers for an identical endpoint, protocol and request."""
    payload = json.dumps(dict(
        model=os.getenv("VLM_MODEL", "qwen3.5-plus"),
        temperature=0, seed=int(os.getenv("MTEDIT_JUDGE_SEED", "42")),
        messages=[dict(role="system", content=system), dict(role="user", content=content)],
    )).encode()
    url = os.environ["VLM_BASE_URL"].rstrip("/") + "/chat/completions"
    fingerprint = digest(PROTOCOL.encode() + url.encode() + payload)
    if cache.exists():
        prior = json.loads(cache.read_text())
        if prior.get("hash") == fingerprint:
            return parse(prior["result"])
    request = urllib.request.Request(url, data=payload, headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["VLM_API_KEY"],
    })
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                answer = json.load(response)["choices"][0]["message"]["content"].strip()
            result = json.loads(answer.removeprefix("```json").removesuffix("```").strip())
            score = parse(result)
            break
        except (OSError, KeyError, IndexError, ValueError, TypeError) as exc:
            if attempt == 3 or (isinstance(exc, urllib.error.HTTPError)
                                and exc.code < 500 and exc.code not in (408, 429)):
                raise
            time.sleep(2 ** attempt)
    write_json(cache, {"hash": fingerprint, "score": score, "result": result})
    return score


def judge(metric: str, images: list[str], history: list[str], cache: Path) -> float:
    system = (ROOT / "prompts" / f"{metric}.md").read_text().strip()
    template = (ROOT / "prompts" / f"{metric}_user.md").read_text().strip()
    text = template.format(
        instruction=history[-1],
        edit_type="unknown",
        edit_prompt_history="\n".join(f"{i}. {p}" for i, p in enumerate(history, 1)),
    )
    content = [{"type": "image_url", "image_url": {"url": url}} for url in images]
    content.append({"type": "text", "text": text})

    def parse(result):
        score = result[metric + "_score"]
        if not valid(score):
            raise ValueError(f"Invalid {metric} score")
        return score

    return complete(system, content, cache, parse)
