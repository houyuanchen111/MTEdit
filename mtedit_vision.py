"""Optional single-GPU scoring for the Step-wise split. Run one model at a time."""

from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import re
import sys
from statistics import fmean

if __package__:
    from .mtedit_core import PROTOCOL, canvas_size, normalized, write_json
    from .mtedit_models import check_runtime, PCA_SHA, model_signature
else:
    from mtedit_core import PROTOCOL, canvas_size, normalized, write_json
    from mtedit_models import check_runtime, PCA_SHA, model_signature

# VisualQuality-R1's non-thinking evaluation prompt, one image per request.
VQ_PROMPT = (
    "You are doing the image quality assessment task. Here is the question: "
    "What is your overall rating on the quality of this picture? The rating should be a float between 1 and 5, "
    "rounded to two decimal places, with 1 representing very poor quality and 5 representing excellent quality. "
    "Please only output the final answer with only one score in <answer> </answer> tags."
)


def rali(root):
    import joblib
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    # Match the float32 matrix math used for the aligned RALI reference runs.
    torch.backends.cuda.matmul.allow_tf32 = True
    folder = root / "RALI"
    pca = (folder / "pca.pkl").read_bytes()
    if hashlib.sha256(pca).hexdigest() != PCA_SHA:
        raise ValueError("Unexpected RALI PCA file")
    mean = torch.as_tensor(
        joblib.load(io.BytesIO(pca)).mean_, device="cuda", dtype=torch.float32
    )
    processor = CLIPProcessor.from_pretrained(folder / "best", local_files_only=True)
    clip = CLIPModel.from_pretrained(folder / "best", local_files_only=True)
    state = torch.load(folder / "ckpt.pt", map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    clip.load_state_dict(
        {k[5:]: v for k, v in state.items() if k.startswith("clip.")}, strict=True
    )
    clip.eval().cuda()
    head = {k[7:]: v.cuda() for k, v in state.items() if k.startswith("scorer.")}
    prototypes = F.normalize(head["prototypes"], dim=-1)
    tau = 1.0 / head["logit_scale"].clamp(min=1e-6)

    def score(image):
        features = clip.get_image_features(
            **processor(images=[image], return_tensors="pt").to("cuda")
        )
        features = getattr(features, "pooler_output", features)
        reduced = ((features - mean) / head["pca_scale"].abs()) @ head[
            "pca_components"
        ].T
        weights = ((F.normalize(reduced, dim=-1) @ prototypes.T) / tau).softmax(-1)
        return (weights @ head["proto_scores"]).item()

    return score


def quality_r1(root):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    path = root / "VisualQuality-R1-7B"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    processor.tokenizer.padding_side = "left"

    def score(image):
        msg = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": VQ_PROMPT},
                ],
            }
        ]
        text = processor.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, add_vision_id=True
        )
        images, videos = process_vision_info([msg])
        inputs = processor(
            text=[text], images=images, videos=videos, padding=True, return_tensors="pt"
        ).to("cuda")
        tokens = model.generate(
            **inputs, do_sample=False, max_new_tokens=512, use_cache=True
        )
        answer = processor.batch_decode(
            tokens[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        parts = re.findall(r"<answer>(.*?)</answer>", answer, re.S)
        value = (parts[-1] if parts else answer).strip()
        if not re.fullmatch(r"\d+(?:\.\d+)?", value):
            raise ValueError(
                f"VisualQuality-R1 returned no numeric score: {value[:100]!r}"
            )
        return float(value)

    return score


def matcher(root):
    import numpy as np
    import torch
    from safetensors.torch import load_file

    check_runtime(root)
    sys.path.insert(0, str(root.resolve()))
    try:
        from roma.models.model_zoo import roma_outdoor
        from roma.utils.kde import kde
    finally:
        sys.path.pop(0)
    params = load_file(root / "matchanything_roma.safetensors")
    weights = {k.removeprefix("matcher.model."): v for k, v in params.items()}
    dino = torch.load(
        root / "dinov2_vitl14_pretrain.pth", map_location="cpu", weights_only=True
    )
    model = roma_outdoor(
        device="cuda",
        weights=weights,
        dinov2_weights=dino,
        coarse_res=560,
        upsample_res=864,
        upsample_preds=True,
        symmetric=True,
        attenuate_cert=True,
    ).eval()
    model.sample_mode = "threshold_balanced"
    model.sample_thresh = 0.05

    def tensor(image):
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

    def score(previous, current, key):
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        rng = torch.Generator(device="cuda").manual_seed(seed)
        warp, certainty = model.self_inference_time_match(
            tensor(previous),
            tensor(current),
            device="cuda",
            resize_by_stretch=True,
            norm_img=False,
        )
        coords, confidence = warp.reshape(-1, 4), certainty.flatten()
        # Threshold-balanced RoMa sampling. Keep the original confidence for filtering.
        sampling = confidence.clone()
        sampling[sampling > 0.05] = 1
        if sampling.sum() == 0:
            return None, 0
        candidates = torch.multinomial(
            sampling, min(20000, len(sampling)), generator=rng
        )
        density = kde(coords[candidates], std=0.1)
        balance = 1 / (density + 1)
        balance[density < 10] = 1e-7
        indices = candidates[
            torch.multinomial(balance, min(5000, len(candidates)), generator=rng)
        ]
        w, h = current.size
        left, right = model.to_pixel_coordinates(coords[indices], h, w, h, w)
        keep = confidence[indices] >= 0.2
        for xy in (left, right):
            keep &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        distances = (
            torch.linalg.vector_norm(left[keep].float() - right[keep].float(), dim=1)
            .cpu()
            .numpy()
        )
        return (
            (float(distances.mean()), len(distances)) if len(distances) else (None, 0)
        )

    return score


def record_key(i, case_id, turn):
    return f"case_{i:06d}::01_step_wise::{i + 1}::{case_id}::{turn}"


def component(name, root, items, cache):
    import torch

    scorer = None
    out = {}
    for i, (case, seed, paths, signature) in enumerate(items):
        cid = case["id"]
        path = cache / name / (signature + ".json")
        if path.exists():
            saved = json.loads(path.read_bytes())
            if (
                saved["case"] != cid
                or saved["signature"] != signature
                or len(saved["values"]) != 8
            ):
                raise ValueError(f"Invalid cache: {path}")
            out[cid] = saved["values"]
            continue
        if scorer is None:
            print(f"Loading {name}", file=sys.stderr, flush=True)
            scorer = {"RALI": rali, "VQ_R1": quality_r1, "Pixel": matcher}[name](root)
        size = canvas_size(seed)
        previous = normalized(seed, size) if name == "Pixel" else None
        values = []
        with torch.inference_mode():
            for turn, p in enumerate(paths):
                image = normalized(p, size)
                if name == "Pixel":
                    values.append(scorer(previous, image, record_key(i, cid, turn)))
                    previous = image
                else:
                    values.append(scorer(image))
        validate(name, values)
        write_json(path, dict(case=cid, signature=signature, values=values))
        out[cid] = values
        print(f"{name} {i + 1}/{len(items)} {cid}", file=sys.stderr, flush=True)
    return out


def validate(name, values):
    if len(values) != 8:
        raise ValueError("Expected eight turns")
    if name == "Pixel":
        for value, count in values:
            if (
                type(count) is not int
                or not 0 <= count <= 5000
                or (count == 0) != (value is None)
            ):
                raise ValueError("Invalid Pixel correspondence count")
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("Invalid Pixel score")
    elif any(not (1 if name == "RALI" else 0) <= value <= 5 for value in values):
        raise ValueError(f"Invalid {name} score")


def summarize(results):
    summary = {}
    for metric, rows in results.items():

        def present(values):
            return [v for v in values if v is not None]

        def mean(values):
            valid = present(values)
            return fmean(valid) if valid else None

        turns = list(zip(*rows.values(), strict=True))
        flat = [v for case in rows.values() for v in case]
        summary[metric] = mean(flat)
        summary[metric + "_by_turn"] = [mean(col) for col in turns]
        summary[metric + "_pairs"] = len(present(flat))
        summary[metric + "_pairs_by_turn"] = [len(present(col)) for col in turns]
    return summary


def score(runs, root, work, metrics):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("DRS and Pixel require a CUDA GPU. Use mae for CPU scoring.")
    results, extra = {}, {}
    version = model_signature(root, metrics)
    components = {
        k: model_signature(root, {k}) for k in ("drs", "pixel") if k in metrics
    }
    extra_protocol = {"canvas": "seed RGB bicubic 1MP stride16"}
    if "drs" in metrics:
        extra_protocol["drs"] = {
            "rali_tf32": True,
            "vq_mode": "non-thinking",
            "batch_size": 1,
            "attention": "sdpa",
        }
    if "pixel" in metrics:
        extra_protocol["pixel"] = {
            "confidence": 0.2,
            "samples": 5000,
            "no_matches": None,
        }
    items = []
    for i, (case, seed, paths) in enumerate(runs):
        h = hashlib.sha256(json.dumps([PROTOCOL, i, case["id"]]).encode())
        for p in [seed, *paths]:
            h.update(hashlib.sha256(p.read_bytes()).digest())
        items.append((case, seed, paths, h.hexdigest()))

    def run(name):
        kind = "pixel" if name == "Pixel" else "drs"
        identity = json.dumps(
            [name, components[kind], extra_protocol[kind]], sort_keys=True
        )
        keyed = [
            (c, seed, paths, hashlib.sha256((identity + sig).encode()).hexdigest())
            for c, seed, paths, sig in items
        ]
        out = component(name, root, keyed, work / "vision-cache")
        gc.collect()
        torch.cuda.empty_cache()
        for vals in out.values():
            validate(name, vals)
        return out

    if "drs" in metrics:
        a, b = run("RALI"), run("VQ_R1")
        extra.update(RALI_by_case=a, VQ_R1_by_case=b)
        results["DRS"] = {
            cid: [(r + v) / 2 for r, v in zip(a[cid], b[cid], strict=True)] for cid in a
        }
    if "pixel" in metrics:
        pixels = run("Pixel")
        results["Pixel"] = {cid: [x[0] for x in row] for cid, row in pixels.items()}
        extra["matches_by_case"] = {
            cid: [x[1] for x in row] for cid, row in pixels.items()
        }
    extra.update({k + "_by_case": v for k, v in results.items()})
    extra["vision_models"] = version
    extra["vision_protocol"] = extra_protocol
    return summarize(results), extra
