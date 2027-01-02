<h1 align="center">MTEdit: Packed Trajectories Beat Rollouts<br>for Multi-Turn Image Editing</h1>

<p align="center">
  Houyuan Chen<sup>1,2,*</sup> · Fanzhou Wang<sup>1,*</sup> · Xiangyu Fan<sup>1,†</sup> · Songlin Yang<sup>2</sup> · Zhitao Yang<sup>1</sup><br>
  Lvmin Zhang<sup>3</sup> · Pei Yang<sup>1,2</sup> · Hao Zhao<sup>4,‡</sup> · Dahua Lin<sup>1</sup> · Lei Yang<sup>1,‡</sup> · Anyi Rao<sup>2,‡</sup>
</p>

<p align="center">
  <sup>1</sup>SenseTime Research &nbsp; <sup>2</sup>HKUST MMLab &nbsp; <sup>3</sup>Stanford University &nbsp; <sup>4</sup>AIR, Tsinghua University<br>
  <sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Project lead &nbsp; · &nbsp; <sup>‡</sup> Co-corresponding authors
</p>

<p align="center">
  <strong><a href="https://houyuanchen111.github.io/mtedit.github.io/">Project Page</a></strong> &nbsp; · &nbsp;
  <strong><a href="https://arxiv.org/abs/2610.23751">arXiv</a></strong> &nbsp; · &nbsp;
  <strong><a href="https://huggingface.co/collections/houyuanchen/mtedit-6b334fc8c3ba1867c96c094c">Hugging Face</a></strong> &nbsp; · &nbsp;
  <strong><a href="https://huggingface.co/houyuanchen/Qwen-Image-Edit-MT">Model</a></strong> &nbsp; · &nbsp;
  <strong><a href="https://huggingface.co/datasets/houyuanchen/MTEdit-Bench">MTEdit-Bench</a></strong>
</p>

<p align="center">
  <a href="#qwen-image-edit-mt">Run the model</a> · <a href="#evaluate-your-model">Evaluate an editor</a> · <a href="AGENTS.md">Agent guide</a> · <a href="#citation">Citation</a>
</p>

## News

**2027-01-02** &nbsp; · &nbsp; We added **Qwen-Image 3.5** to the [Step-wise leaderboard](https://houyuanchen111.github.io/mtedit.github.io/#leaderboard). The [generated images and scores](https://huggingface.co/datasets/houyuanchen/MTEdit-Bench/tree/main/results/step_wise) cover all 100 cases for both Detailed and Short prompts. Want to see your model on the leaderboard? [Open a pull request](https://github.com/houyuanchen111/MTEdit/pulls) with a link to the model and instructions for running it. We’ll evaluate it on MTEdit-Bench.

**2026-12-29** &nbsp; · &nbsp; [Qwen-Image-Edit-MT weights](https://huggingface.co/houyuanchen/Qwen-Image-Edit-MT) and [multi-turn inference code](#inference) are available. Try the [three-edit example](examples/kitten.json) on a single GPU.

**2026-12-26** &nbsp; · &nbsp; We released **[Step-wise results](https://huggingface.co/datasets/houyuanchen/MTEdit-Bench/tree/main/results/step_wise)** for 20 models. Explore the [leaderboard](https://houyuanchen111.github.io/mtedit.github.io/#leaderboard) or [compare two models side by side](https://houyuanchen111.github.io/mtedit.github.io/#compare) across eight turns on three examples. Download the generated images and per-turn scores from Hugging Face for both [Detailed](https://huggingface.co/datasets/houyuanchen/MTEdit-Bench/tree/main/results/step_wise/detailed) and [Short](https://huggingface.co/datasets/houyuanchen/MTEdit-Bench/tree/main/results/step_wise/short) prompts.

**2026-12-25** &nbsp; · &nbsp; We released the **[MTEdit Step-wise Sub-bench](https://huggingface.co/datasets/houyuanchen/MTEdit-Bench/viewer/step_wise/test)** and its **[evaluation code](mtedit.py)**. Each of the 100 starting images comes with eight edits in both Detailed and Short form. The [evaluation guide](#evaluate-your-model) covers all 800 edits, including the [judge prompts and scoring rules](#scoring).

## Overview

An editor can follow every new request and still lose details from earlier turns. When we generate training examples one edit at a time, each mistake becomes part of the next input. Our **packed trajectory canvas (PTC)** method generates several stages of an edit together on one canvas. We then separate the panels into an ordered sequence of training examples.

We used this approach to build **MTEdit**, a dataset of 500,000 trajectories spanning 2.69 million edits, and trained **Qwen-Image-Edit-MT** on these sequences. The [paper](https://arxiv.org/abs/2610.23751) introduces **MTEdit-Bench** for both step-wise edits and requests that depend on earlier turns. The public evaluation code covers the Step-wise Sub-bench.

## Qwen-Image-Edit-MT

[Download the weights](https://huggingface.co/houyuanchen/Qwen-Image-Edit-MT) · [Installation](#installation) · [Run an edit](#inference) · [Generate benchmark predictions](#generate-step-wise-predictions)

Qwen-Image-Edit-MT adapts [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) for sequential editing. Give it one image and a list of edits. Each turn uses the latest image and an attention cache of earlier images and instructions. The model never sees the next instruction in advance.

[![Source image and three edits to the kitten’s collar, bell and surroundings](./examples/kitten.webp)](./examples/kitten.webp)

*Left to right, the original image, a teal collar, a silver bell and a red ball of yarn. The gold bell disappears during the first edit, illustrating how a small detail can be lost.*

### Installation

We tested on Linux with Python 3.11, PyTorch 2.6.0 (CUDA 12.4), Diffusers 0.39.0 and Transformers 5.14.1. Use a dedicated environment and a BF16-capable GPU with a compatible NVIDIA driver. The runner uses PyTorch attention directly. No separate FlashAttention installation is required.

**Hardware.** We used one NVIDIA H100 80 GB. The three-turn example peaked at 71–73 GiB of GPU memory with the default cache. Longer sequences can also use tens of gigabytes of host memory.

```bash
git clone https://github.com/houyuanchen111/MTEdit.git
cd MTEdit
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-inference.txt
python -m pip check
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Run `python -m unittest test_inference test_metrics` to check the installation without a GPU or model download. The tests exercise the prompt order, cache updates, interrupted runs and scoring helpers.

The first run downloads about **99 GB** into the Hugging Face cache. This includes the 81.7 GB FP32 transformer and the base model’s processor, text encoder and VAE. The runner loads weights in BF16 and skips the original base transformer. Set `HF_HOME` before running to choose a cache location. Allow extra space for the environment and outputs.

### Inference

**Reproduce the preview.** The [instructions](examples/kitten.json) are the first three Short prompts from Step-wise case 011.

```bash
python inference.py --image assets/case-011.jpg --prompts examples/kitten.json --output predictions/kitten
```

Open the numbered PNGs in `predictions/kitten/` in order. Use a new output directory for each run. Small differences are possible across GPUs and software versions.

**Try your own image.** Pass one `--prompt` for a single edit, or repeat it for multiple turns. Keep all edits for one image in the same invocation so the model retains its history.

```bash
python inference.py --image assets/case-011.jpg \
  --prompt "Change the collar to a woven teal collar." \
  --prompt "Add a silver bell to it." \
  --output predictions/collar
```

<details>
<summary>Local weights, generation settings and Python interface</summary>

For offline inference, point `--model` at the directory containing `transformer/` and `--base` at the directory containing `processor/`, `text_encoder/` and `vae/`.

```bash
python inference.py --offline --model ./models/Qwen-Image-Edit-MT --base ./models/Qwen-Image-Edit-2511 \
  --image assets/case-011.jpg --prompts examples/kitten.json --output predictions/offline
```

The runner resizes and center-crops the input to about one megapixel on a 32-pixel grid. The defaults are `--steps 40`, `--guidance 3` and `--seed 42`. A single generator supplies fresh noise at each turn. The Euler schedule uses shift 3. Single-turn guidance encodes an empty instruction. Multi-turn guidance zeroes the text embeddings across the trajectory, so the first output can differ between the two modes.

The KV cache grows with the edit history. `--cache auto` keeps the first parts of the history on the GPU and spills additional entries to host memory when the cache budget is reached. Use `--cache cpu` to keep the full history in host memory. Model weights and computation stay on the GPU.

To reuse the loaded weights across images, call `edit` once per image. Each call resets the cache. The example below saves one PNG per turn in the current directory.

```python
from PIL import Image
from mtedit_pipeline import MTEditPipeline

editor = MTEditPipeline()
edits = ["Make the collar teal.", "Add a silver bell to it."]
with Image.open("assets/case-011.jpg") as image:
    for turn, result in enumerate(editor.edit(image, edits), 1):
        result.save(f"edit-{turn}.png")
```

</details>

### Generate Step-wise predictions

Run a complete eight-turn case before scaling up. The first command generates predictions with full history. The second checks the files without calling a judge.

```bash
python inference.py --step-wise --limit 1 --output predictions/mt-smoke
python mtedit.py eval --outputs predictions/mt-smoke --limit 1 --check
```

Expect `Validated 8 predictions`. To extend the same run to all 100 cases, remove `--limit 1` and add `--resume` to the generation command. Completed cases are reused. Interrupted cases restart from their seed images. Keep the same weights, paths and settings.

```bash
python inference.py --step-wise --output predictions/mt-smoke --resume
python mtedit.py eval --outputs predictions/mt-smoke --check
```

Detailed is the default. For Short, use a fresh output folder and pass `--variant short` to both generation and evaluation commands. For a local dataset, pass `--data PATH_TO_DATASET` to both commands. See [evaluation](#evaluate-your-model) for scoring.

## MTEdit Step-wise Sub-bench

[Preview all 100 cases](https://huggingface.co/datasets/houyuanchen/MTEdit-Bench/viewer/step_wise/test) · [Download images and prompts](https://huggingface.co/datasets/houyuanchen/MTEdit-Bench/tree/main/benchmark/step_wise)

**Can an editor change the kitten’s fur on turn eight and keep the teal collar from turn one?**

| Original | Turn 1 · Teal collar | Turn 4 · Two toys | Turn 8 · Richer markings |
|:---:|:---:|:---:|:---:|
| ![Kitten with a striped collar](assets/case-011.jpg) | ![Teal woven collar](assets/case-011-turn-1.jpg) | ![Red yarn and a mint mouse](assets/case-011-turn-4.jpg) | ![Richer orange markings and the earlier edits](assets/case-011-turn-8.jpg) |

In this archived example, Qwen-Image-Edit-MT scored **10/10 for instruction following on all eight turns**. Its content consistency score fell from **10 to 6**. Each new edit used the previous prediction as its starting point.

<details>
<summary><strong>Inspect all eight edits and their raw scores</strong></summary>

Case `case-011`. Captions summarize the original instructions. Open any image for the full resolution.

| 1 · Teal collar | 2 · Silver bell | 3 · Red yarn | 4 · Mint mouse |
|:---:|:---:|:---:|:---:|
| ![Turn 1](assets/case-011-turn-1.jpg) | ![Turn 2](assets/case-011-turn-2.jpg) | ![Turn 3](assets/case-011-turn-3.jpg) | ![Turn 4](assets/case-011-turn-4.jpg) |
| IF 10 · CC 10 | IF 10 · CC 10 | IF 10 · CC 10 | IF 10 · CC 10 |

| 5 · Sage couch | 6 · Navy blanket | 7 · Warmer sunlight | 8 · Deeper orange fur |
|:---:|:---:|:---:|:---:|
| ![Turn 5](assets/case-011-turn-5.jpg) | ![Turn 6](assets/case-011-turn-6.jpg) | ![Turn 7](assets/case-011-turn-7.jpg) | ![Turn 8](assets/case-011-turn-8.jpg) |
| IF 10 · CC 9 | IF 10 · CC 9 | IF 10 · CC 8 | IF 10 · CC 6 |

</details>

[Quick start](#quick-start) · [Evaluate your model](#evaluate-your-model) · [Scoring](#scoring) · [Citation](#citation)

## Quick start

### Evaluate with an AI agent

Give your coding agent the [evaluation instructions](AGENTS.md) and the path to your predictions. You can paste this request after replacing the prediction path.

> Read AGENTS.md and evaluate my predictions at `predictions/my-model` on the MTEdit Step-wise Sub-bench using Detailed prompts. Use `--hf-repo houyuanchen/MTEdit-Bench`. Validate all 800 predictions. Run MAE, DRS and Pixel locally on one GPU. Use Qwen3.5-Plus for IF and CC if I have authorized the judge endpoint. Check one case before running the full split. Return the scores, coverage, settings and report path.

To generate predictions, give the agent your editor command or model entry point and a fresh output directory. The [adapter example](example_editor.py) shows how the runner passes each image and instruction.

### Run from the command line

Run the following commands from the repository root with Python 3.10 or later.

**Try one eight-turn case.** The runner uses `../hf/benchmark/step_wise/` if present. Otherwise it downloads only the [Step-wise files](https://huggingface.co/datasets/houyuanchen/MTEdit-Bench/tree/main/benchmark/step_wise) from Hugging Face. Each record contains a starting image and two sets of eight English instructions. [uv](https://docs.astral.sh/uv/) installs the script dependencies automatically.

```bash
uv run mtedit.py eval --editor example_editor.py --outputs predictions/demo --limit 1 --check
```

Expect `Validated 8 predictions`. The [example editor](example_editor.py) copies each input so you can check the whole file workflow without a model or judge. Keep this demo folder separate from model runs.

<details>
<summary>Use pip, change the data location or verify a download</summary>

Install once with `python -m pip install -r requirements.txt` and replace `uv run` with `python` in the examples. Point `--data` to the folder containing `benchmark/step_wise/`.

```bash
python mtedit.py verify --data ../hf
```

The runner checks the manifest and all 100 seed hashes even for a one-case run. If verification fails, check for Git LFS pointers or a modified metadata file. Use `--hf-repo houyuanchen/MTEdit-Bench` in place of `--data ../hf` to explicitly select the published dataset.

</details>

## Evaluate your model

Start each case from its seed image and reset the editor’s history. Give the editor one instruction at a time, in order. Feed its output into the next turn and keep future instructions hidden. Record the prompt variant, editor checkpoint, history policy and judge settings with your results.

**Detailed is the default.** The editor receives `instructions`. For Short, use `--variant short` to select `short_instructions`. IF and CC always use the original Short prompts. Keep the two runs in separate directories and pass the matching variant when scoring existing outputs.

```bash
uv run mtedit.py eval --editor ./my_editor.py --outputs predictions/my-model/detailed --check
uv run mtedit.py eval --editor ./my_editor.py --variant short --outputs predictions/my-model/short --check
```

### 1. Check existing predictions or run an editor

Seed files run from `case-000.jpg` to `case-099.jpg`. Use the exact `id` from `benchmark/step_wise/metadata.jsonl` as each directory name. Number outputs from **1 through 8**. The seed stays in the dataset.

```text
predictions/my-model/
└── case-011/
    ├── 1.png
    ├── 2.png
    ├── …
    └── 8.png
```

Supply one file per turn with a lowercase `png`, `jpg`, `jpeg` or `webp` extension. Validate all 800 predictions without sending images anywhere.

```bash
uv run mtedit.py eval --outputs predictions/my-model --check
```

**Generating from scratch?** Add `--editor ./my_editor.py` to the command. The runner passes three positional arguments to the editor for each missing turn.

| Argument | What the editor receives |
|---|---|
| `1` | Path to the seed on turn one, then the last prediction |
| `2` | Current instruction as one string |
| `3` | Destination path for the output PNG |

Python adapters run with the runner’s interpreter. An executable wrapper can use a separate environment or call a running model server. The runner starts a new process for each edit and reuses existing files. Use a fresh output directory when changing models or regenerating a case.

### 2. Select metrics

| Command | Scores | Requirements |
|---|---|---|
| `eval --metrics local` | MAE, DRS, Pixel | One CUDA GPU and local weights |
| `eval --metrics all` | IF, CC, MAE, DRS, Pixel | GPU, local weights and Qwen3.5-Plus |
| `eval --metrics drs` or `eval --metrics pixel` | One selected score | GPU and corresponding weights |
| `eval --metrics gpu` | DRS, Pixel | GPU and local weights |
| `mae` | MAE | CPU only |
| `eval` | IF, CC, MAE | Qwen3.5-Plus |

**Set up GPU scoring once.** Use a Python 3.11 environment with a CUDA build of PyTorch and matching torchvision. Run the following commands in that environment. A plain `uv run mtedit.py` creates a separate environment with only the CPU dependencies.

```bash
python -m pip install -r requirements-gpu.txt
python mtedit_models.py
```

The [downloader](mtedit_models.py) fetches [RALI](https://huggingface.co/ByteDance/Q-Insight/tree/main/RALI), [VisualQuality-R1-7B](https://huggingface.co/TianheWu/VisualQuality-R1-7B), [MatchAnything-RoMa weights](https://huggingface.co/vismatch/matchanything-roma), [DINOv2](https://github.com/facebookresearch/dinov2) and the [RoMa runtime](https://huggingface.co/spaces/LittleFrog/MatchAnything/tree/main/imcui/third_party/MatchAnything/third_party/ROMA/roma). It checks the runtime against [pinned hashes](roma_sha256.json). Allow about 22 GB for model files. Set `MTEDIT_MODELS` before setup and evaluation to change the default `~/.cache/mtedit/vision-v1`. Use `python mtedit_models.py --metrics pixel` or `--metrics drs` for just one metric.

**Run all three local metrics.** After setup, the [GPU scorer](mtedit_vision.py) runs one model at a time without sending images to a service. Use `CUDA_VISIBLE_DEVICES` to select a GPU.

```bash
python mtedit.py eval --metrics local --outputs predictions/my-model --limit 1
python mtedit.py eval --metrics local --outputs predictions/my-model
```

Reports go to `predictions/my-model/.mtedit/mtedit-1mp-s16-v1/local-1.json` and `local-100.json`. The filename prefix matches the selected mode. Matching GPU results are cached by model component and case. You can resume or switch from `local` to `all` without repeating completed GPU work.

**CPU-only MAE.**

With predictions and the dataset on disk, this command needs no judge or API key.

```bash
uv run mtedit.py mae --outputs predictions/my-model
```

The file `mae-100.json` contains the overall `mae`, the eight means in `mae_by_turn`, their full-frame counterparts and ordered `[mae, mae_full]` pairs in `mae_by_case`. All selected cases must be complete. Use `--limit 1` for a quick check. The copy editor should give zero for every turn.

### 3. Run all five metrics with Qwen3.5-Plus

MTEdit-Bench uses **[Qwen3.5-Plus](https://www.alibabacloud.com/help/en/model-studio/qwen3-5-plus)** as the vision-language model (VLM) judge for **instruction following (IF)** and **content consistency (CC)**. To compare with our results, use `qwen3.5-plus` with temperature 0 and seed 42. Report scores from other judges separately.

Set `VLM_BASE_URL` to a trusted OpenAI-compatible endpoint that serves this model, including the `/v1` suffix. Supply `VLM_API_KEY` through the environment. The judge receives images and instructions. MAE, DRS and Pixel run locally.

```bash
export VLM_MODEL=qwen3.5-plus
export MTEDIT_JUDGE_SEED=42
python mtedit.py eval --metrics all --outputs predictions/my-model --limit 1
```

Check `predictions/my-model/.mtedit/mtedit-1mp-s16-v1/all-1.json` before continuing. Budget **16 judge calls per case** and **1,600 for a full uncached run**. Calls may incur charges.

```bash
python mtedit.py eval --metrics all --outputs predictions/my-model
```

The full `all-100.json` report includes aggregate and per-turn scores, raw IF/CC pairs, RALI and VisualQuality-R1 scores, match counts and per-case measurements. Check `cases`, `pairs` and `Pixel_pairs` before comparing models. Rerunning reuses matching judge responses. For IF, CC and MAE alone, omit `--metrics all` and read `mtedit-100.json`.

## Scoring

**New judge inputs.** Keep [mtedit_core.py](mtedit_core.py) and the prompts directory next to the runner. Protocol `mtedit-1mp-s16-v1` sets one canvas for the full sequence from the EXIF-oriented seed. Scale to 1,000,000 pixels at the original aspect ratio and round both dimensions to the nearest multiple of 16. IF and CC receive lossless RGB PNGs resized with bicubic interpolation, without padding or cropping. The report records the protocol and the canvas for each case. Archived judge scores may use different input sizes.

| Metric | Evidence used | Available for new runs |
|---|---|:---:|
| [IF · Instruction following](prompts/instruction_following.md) | Previous image, current prediction and current instruction | Yes |
| [CC · Content consistency](prompts/consistency.md) | Original seed, current prediction and all instructions so far | Yes |
| `mae` | Mean absolute RGB change on the least-changed 80% of pixels from the previous image | Yes, offline |
| DRS ↑ | Mean of RALI and VisualQuality-R1 on each prediction | Yes, GPU |
| Pixel ↓ | Mean displacement of matched points between successive images, in pixels | Yes, GPU |

**DRS.** On the same 1 MP canvas, average the RALI and VisualQuality-R1 scores for each predicted image. VisualQuality-R1 uses non-thinking mode, greedy decoding, batch size 1 and SDPA. The report includes both components.

**Pixel.** MatchAnything-RoMa matches the previous image to the prediction, starting with the seed. Sample up to 5,000 correspondences and keep in-bounds matches with confidence at least 0.2. Average Euclidean distances within each image pair, then give each valid pair equal weight. A pair without valid matches receives `null` and is excluded from the mean. `Pixel_pairs` counts valid image pairs and `matches_by_case` counts matched points for each turn.

**MAE.** Turn 1 compares the distributed JPEG seed with the first prediction. Turns 2–8 compare consecutive predictions. Apply EXIF orientation, convert to float32 RGB and resize each channel with Lanczos to the [fixed width and height for that case](grids.json), taken from Qwen-Image-Edit-MT outputs. Clip values to [0, 255]. No geometric registration is applied.

For each pixel, average the three absolute channel differences. Keep the smallest `floor(0.8 × width × height)` values, breaking ties in row-major order. Average the retained absolute channel differences to get `mae` (P80). The companion value `mae_full` uses every pixel. Each image pair has equal weight. Both values range from 0 to 255 and are unaffected by IF/CC failures. A lower value indicates less change. An editor that copies its input scores zero, so read this alongside instruction following.

**Failure propagation.** IF and CC each range from 0 to 10. When either first falls below 6, keep both scores for that turn. Count both as zero on every later turn of that case. The next case starts fresh. All eight turns stay in the denominator.

| Example | Turn 1 | Turn 2 | Turn 3 |
|---|---:|---:|---:|
| Raw IF / CC | 6 / 6 | 9 / 5 | 8 / 9 |
| Counted IF / CC | 6 / 6 | 9 / 5 | 0 / 0 |

<details>
<summary>Audit the reference scores</summary>

[Raw scores](scores.json) are keyed by model and case ID. Each case has eight ordered rows of `[IF, CC, DRS, displacement_px]`. The [runner](mtedit.py) applies the cutoff before averaging. The current runner uses IF v3 and CC v2.

The archive uses `displacement_px` for Pixel. The failure rule affects IF and CC only.

</details>

## License

The [Qwen-Image-Edit-MT checkpoint](https://huggingface.co/houyuanchen/Qwen-Image-Edit-MT) and the inference code in [inference.py](inference.py), [mtedit_pipeline.py](mtedit_pipeline.py), [mtedit_attention.py](mtedit_attention.py) and [test_inference.py](test_inference.py) are licensed under [Apache 2.0](licenses/Apache-2.0.txt). This grant covers those files and weights only. The benchmark, example images, third-party models and dependencies retain their respective terms.

## Citation

If you find MTEdit or MTEdit-Bench helpful in your research, please consider citing our [paper](https://arxiv.org/abs/2610.23751).

```bibtex
@misc{chen2026mtedit,
  title         = {{MTEdit}: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing},
  author        = {Houyuan Chen and Fanzhou Wang and Xiangyu Fan and Songlin Yang and Zhitao Yang and Lvmin Zhang and Pei Yang and Hao Zhao and Dahua Lin and Lei Yang and Anyi Rao},
  year          = {2026},
  eprint        = {2610.23751},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.23751}
}
```

> Interested in training an editor for longer sequences? In our follow-up work, [**MT Forcing**](https://houyuanchen111.github.io/mt-forcing.github.io/), we train the editor on its own intermediate outputs to help it preserve earlier edits and image quality across turns. [Read the paper](https://arxiv.org/abs/2610.25404).
