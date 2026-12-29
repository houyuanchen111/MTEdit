# Evaluate an editor on MTEdit-Bench

Run from the repository root. This standalone runner supports the **MTEdit Step-wise Sub-bench**.
A full run covers 100 cases × 8 turns. Use `mtedit.py` for evaluation.
Running it without arguments only replays the historical tables.

## 1. Find the inputs

- Use `../hf` when it contains `benchmark/step_wise/metadata.jsonl` and 100 JPEGs. Otherwise the runner downloads just this sub-bench from `houyuanchen/MTEdit-Bench`. For a custom checkout use `--data PATH`. For a different Hub ID use `--hf-repo OWNER/DATASET`.
- Locate the user's prediction directory or editor adapter. Reuse predictions when available. Keep each checkpoint and generation configuration in a separate directory.
- If the model location is missing, check the user's workspace and instructions first. Ask for the missing path or dataset ID if needed. The bundled scores and example images are for reference.

Use Python 3.10+ in an isolated environment. For CPU-only workflows with uv, replace `python mtedit.py` with `uv run mtedit.py` and skip the pip install.

```bash
python -m pip install -r requirements.txt
DATA="houyuanchen/MTEdit-Bench"
OUT="predictions/my-model"
python mtedit.py verify --hf-repo "$DATA"
```

Verification checks the manifest and **all 100 seed hashes** even with `--limit 1`. For checksum errors, check the dataset version and Git LFS downloads. Keep the published checksums intact.

## 2. Validate predictions without a judge

**Existing predictions.** Expect `$OUT/case-000/1.png` through `8.png`, then `case-001` through `case-099`. Each turn must have exactly one lowercase `.png`, `.jpg`, `.jpeg` or `.webp` file. Check that the producer used the matching seeds, case IDs, prompt order and previous outputs. The file check verifies presence and decodability.

```bash
python mtedit.py eval --hf-repo "$DATA" --outputs "$OUT" --check
```

**Generating predictions.** If necessary, adapt the user's model to the [example interface](example_editor.py). The runner invokes `EDITOR INPUT_IMAGE INSTRUCTION OUTPUT_PNG` once per missing turn. The instruction is a single argument. Save a PNG to the exact destination. Python adapters use the runner's interpreter. For large models, use a thin client to a persistent model process.

```bash
EDITOR="./my_editor.py"
python mtedit.py eval --hf-repo "$DATA" --outputs "$OUT" --editor "$EDITOR" --limit 1 --check
python mtedit.py eval --hf-repo "$DATA" --outputs "$OUT" --editor "$EDITOR" --check
```

Use **Detailed** (`instructions`) by default. For **Short** (`short_instructions`), include `--variant short` in every generation, validation and scoring command. Keep separate output directories for each variant. For existing predictions, check which prompts were used. Both variants use `short_instructions` for IF and CC. Start each case from its seed, reset history between cases, and feed each prediction to the next turn. Keep future prompts hidden. Preserve the original output resolution. The runner handles resizing. `--check` skips scoring, but an editor can still consume compute or call an API. Existing files are reused, so regenerate in a fresh directory after changing a model or fixing an earlier turn.

Expect `Validated 8 predictions` for one case and `Validated 800 predictions` for the full split. `--limit N` selects the first N records. A partial run is a diagnostic.

## 3. Score the requested metrics

For GPU scoring, use Python 3.11 with CUDA PyTorch and a matching torchvision build. Run the following once in the same environment as the scorer. The plain `uv run mtedit.py` environment lacks GPU dependencies. The [downloader](mtedit_models.py) uses about 22 GB of disk space. Reuse prepared models via `MTEDIT_MODELS` or the default `~/.cache/mtedit/vision-v1`.

```bash
python -m pip install -r requirements-gpu.txt
python mtedit_models.py
```

For DRS or Pixel alone, add `--metrics drs` or `--metrics pixel` to the downloader and use the same mode for evaluation. Choose the evaluation mode from the user's request.

- `local` runs MAE, DRS and Pixel on one GPU without a judge.
- `all` adds IF and CC. These send images and instructions to the authorized vision endpoint. Read `VLM_BASE_URL` (including `/v1`) and `VLM_API_KEY` from the environment. Never print or commit secrets. Defaults are `VLM_MODEL=qwen3.5-plus`, temperature 0 and `MTEDIT_JUDGE_SEED=42`. Budget 16 calls per case and 1,600 for the full uncached split before retries.
- `gpu` runs DRS and Pixel. `judge` runs IF, CC and MAE without requiring GPU models. `mae` works on CPU with no credentials. Run available requested metrics if a dependency is missing, then report any remaining gaps.

```bash
MODE=local
python mtedit.py eval --metrics "$MODE" --hf-repo "$DATA" --outputs "$OUT" --limit 1
python mtedit.py eval --metrics "$MODE" --hf-repo "$DATA" --outputs "$OUT"
```

Inspect the one-case report before scaling up. Resume with the same output directory. Matching GPU components and judge responses are cached. Changing from `local` to `all` reuses completed GPU work.

## 4. Check and report the result

- Read `$OUT/.mtedit/mtedit-1mp-s16-v1/MODE-N.json` with N equal to the case count. The `judge` mode uses `mtedit-N.json`. MAE alone writes `$OUT/mae-N.json`.
- For a full run, verify `cases=100`, `pairs=800` and eight turns per case. Report the model, checkpoint, generation settings, generation variant, manifest hash, coverage, protocol, judge settings when used, aggregate scores and report path. Label partial results and missing metrics.
- For DRS, check `DRS_pairs`, `RALI_by_case` and `VQ_R1_by_case`. For Pixel, report `Pixel_pairs` out of 800. Zero-match pairs are null and excluded. Pixel measures displacement in pixels. MAE measures RGB change. Report them separately.
- Use the aggregate IF and CC from the report. The [failure rule](README.md#scoring) keeps the first turn with either score below 6, then zeros both scores on later turns. It never changes DRS, Pixel or MAE.
