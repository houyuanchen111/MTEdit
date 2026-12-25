"""Prepare pinned public checkpoints and verify the external RoMa runtime."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

DEFAULT_DIR = Path(os.getenv("MTEDIT_MODELS", "~/.cache/mtedit/vision-v1")).expanduser()
RALI = "8dc8e4c3c119fe589c1f48143126d7e2be2f19c7"
VQ = "12852ce5718dac0d1bd32845d462a6027374ceec"
ROMA = "6a7bcb589ec8da3a9e861e799122beaa5eba2193"
MATCH = "5f0b730663731dacffcc636265ef81220712d10e"
PCA_SHA = "b0a449d965585f0cce5b07a38c4f97bdbd99aabe5bc16705e9e31105e2e11921"
DINO = "dinov2_vitl14_pretrain.pth"
WEIGHTS = "matchanything_roma.safetensors"
HASHES = {
    "RALI/ckpt.pt": "c817c2f165739a71a9583e1079405b3d6d2f18cd5d50b6b15c1f46c28cb1b8f1",
    "RALI/pca.pkl": PCA_SHA,
    WEIGHTS: "44c1187d2ed3fdfd08c813f3a226407565210173f3adf5ad3c25efebb55eba3a",
    DINO: "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
}
RUNTIME = json.loads(Path(__file__).with_name("roma_sha256.json").read_text())


def verify(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def check_runtime(root):
    for name, expected in RUNTIME.items():
        verify(root / name, expected)


def model_signature(root, metrics):
    revisions = {}
    files = []
    if "drs" in metrics:
        revisions.update(RALI=RALI, VisualQuality_R1=VQ)
        files += [
            "RALI/pca.pkl",
            "RALI/ckpt.pt",
            "RALI/best/config.json",
            "RALI/best/model.safetensors",
            "VisualQuality-R1-7B/config.json",
            "VisualQuality-R1-7B/model.safetensors.index.json",
        ]
        files += [
            f"VisualQuality-R1-7B/model-{i:05d}-of-00004.safetensors"
            for i in range(1, 5)
        ]
    if "pixel" in metrics:
        revisions.update(RoMa=ROMA, MatchAnything=MATCH, DINOv2=HASHES[DINO])
        files += [DINO, WEIGHTS, *RUNTIME]
    missing = [s for s in files if not (root / s).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {root / missing[0]}. Run python mtedit_models.py --models {root}"
        )
    stat = {
        s: [(root / s).stat().st_size, (root / s).stat().st_mtime_ns] for s in files
    }
    revisions["file_signature"] = hashlib.sha256(
        json.dumps(stat, sort_keys=True).encode()
    ).hexdigest()
    return revisions


def install(root, metrics):
    from huggingface_hub import hf_hub_download, snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    if "drs" in metrics:
        snapshot_download(
            "ByteDance/Q-Insight",
            revision=RALI,
            local_dir=root,
            allow_patterns=["RALI/best/*", "RALI/ckpt.pt", "RALI/pca.pkl"],
        )
        snapshot_download(
            "TianheWu/VisualQuality-R1-7B",
            revision=VQ,
            local_dir=root / "VisualQuality-R1-7B",
            allow_patterns=["*.json", "*.txt", "*.safetensors"],
        )
        for name in ("RALI/ckpt.pt", "RALI/pca.pkl"):
            verify(root / name, HASHES[name])
    if "pixel" in metrics:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            part = Path(tmp) / "weights"
            if not (root / WEIGHTS).exists():
                file = hf_hub_download(
                    "vismatch/matchanything-roma", "model.safetensors", revision=MATCH
                )
                shutil.copyfile(file, part)
                verify(part, HASHES[WEIGHTS])
                part.replace(root / WEIGHTS)
            else:
                verify(root / WEIGHTS, HASHES[WEIGHTS])
            if not (root / DINO).exists():
                with (
                    urllib.request.urlopen(
                        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/" + DINO,
                        timeout=120,
                    ) as r,
                    part.open("wb") as f,
                ):
                    shutil.copyfileobj(r, f)
                verify(part, HASHES[DINO])
                part.replace(root / DINO)
            else:
                verify(root / DINO, HASHES[DINO])
        prefix = "imcui/third_party/MatchAnything/third_party/ROMA/"
        for name, sha in RUNTIME.items():
            dest = root / name
            if not dest.exists():
                file = hf_hub_download(
                    "LittleFrog/MatchAnything",
                    prefix + name,
                    repo_type="space",
                    revision=ROMA,
                )
                verify(Path(file), sha)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)
        check_runtime(root)
    print("Ready", root, model_signature(root, metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--metrics", choices=("drs", "pixel", "both"), default="both")
    args = parser.parse_args()
    install(args.models, {"drs", "pixel"} if args.metrics == "both" else {args.metrics})
