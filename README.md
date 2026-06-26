# RU → Abkhazian translator (Yandex contest)

NLLB-600M + `abk_Cyrl` extension (primary). Gemma 4 baseline — optional.

## Status

| Stage | Done |
|-------|------|
| Days 1–7 infra | ✅ tests, Docker, preflight |
| `submission.zip` | ✅ ~2.29 GB (smoke fine-tune) |
| Full GPU train | ⏳ `training/GPU_RUN.md` |

## Quick start (NLLB)

```powershell
cd ru-abkhazian-translator
pip install -r requirements-dev.txt

# Weights already in weights/ after export — or:
# python scripts/export_nllb_weights.py

make preflight
make local-smoke
# Upload: submission.zip (root of repo)
```

GPU fine-tune: `make train-nllb-gpu` then `make repackage-after-train`

## Quick start (legacy Gemma)

Optional baseline from `dataset/gemma-4/` (not in `submission.zip`). NLLB is the primary backend.

## Contest layout

| Path | Role |
|------|------|
| `solution.py` | Entrypoint |
| `Dockerfile` | Offline image (`cr.yandex/...` base) |
| `weights/` | NLLB weights + `model_backend.json` (required in zip) |
| `src/` | Translator + I/O helpers |

Input: `/workspace/input.pickle` — `[{rid, src}, ...]`  
Output: `/workspace/output.json` — `[{rid, translation}, ...]`

## Local commands

```bash
make test
make package-dry          # validate zip layout (needs weights/)
make package              # submission.zip
python scripts/preflight_submission.py --skip-tests
make benchmark-pickle   # data/benchmark-515.pickle (plan day 1)
make compliance         # COMPLIANCE.md + zadanie tests
npm install             # once, for `npx nx run ru-abkhazian-translator:test`
```

Nx: `npx nx run ru-abkhazian-translator:test`

## Dataset (training, not in submission zip)

- `dataset/ab-ru-parallel.csv` — parallel corpus
- `dataset/ab-mono.txt` — monolingual Abkhazian
- `dataset/gemma-4/` — official baseline template

### Day 7 — Упаковка и preflight

```bash
make preflight          # тесты + zip layout + Docker image size
make local-smoke        # без Docker
make docker-smoke       # образ + 5 примеров
python scripts/package_submission.py   # submission.zip
```

Чеклист загрузки: `data/contest-checklist.md`

### Day 5 — Inference optimization

```bash
# Compare copy baseline vs NLLB on dev holdout:
make compare-dev-models

# Timing estimate (515 items, use --limit on CPU):
make benchmark-nllb
```

NLLB inference uses length bucketing, `num_beams=5`, dynamic `max_new_tokens = min(256, 32 + 3×src_tokens)`.

### Day 4 — NLLB fine-tune + contest submission

```bash
pip install -r requirements-train.txt

# Full fine-tune (GPU recommended):
python scripts/train_nllb.py --export-weights

# Smoke on CPU/GPU subset (no dev eval — faster):
make train-nllb-smoke

# Full fine-tune on GPU (178k pairs, ~3 epochs):
python scripts/train_nllb.py --export-weights

# Dev BLEU after export:
make eval-nllb-dev

python scripts/package_submission.py   # submission #2
```

`download_weights.py` now prepares **NLLB-600M + abk_Cyrl** in `./weights`.

### Day 3 — NLLB probe & training prep

```bash
pip install -r requirements-train.txt
make probe-nllb                    # abk_Cyrl not in FLORES → extension required
make probe-nllb-zeroshot           # 100 dev pairs, extended tokenizer
make train-nllb-dry                # tokenization smoke (no GPU train)
python scripts/train_nllb.py       # full fine-tune (GPU, day 4)
```

Config: `training/nllb_train_config.json` · Report: `data/nllb-probe-report.json`

### Day 2 — local dev BLEU

```bash
make prepare-parallel          # data/dev-holdout.json (3k), train-parallel.jsonl
make eval-dev-copy             # sanity: copy RU→hypothesis (~contest copy baseline)
python scripts/eval_dev_bleu.py --hypothesis out/output.json
```

See `../plan.md` for the full day-by-day plan.
