# GPU fine-tune (полный корпус)

Требования: CUDA, `pip install -r requirements-train.txt`, данные `make prepare-parallel`.

## Быстрый старт (L4 24 GB)

```powershell
cd ru-abkhazian-translator
make train-nllb-gpu
```

Или явно:

```powershell
python scripts/train_nllb.py --epochs 3 --batch-size 8 --skip-eval --export-weights
```

После обучения:

```powershell
python scripts/export_nllb_weights.py
python scripts/eval_nllb_dev.py --limit 500
python scripts/package_submission.py
make docker-smoke
```

## Гиперпараметры

| Параметр | Значение (проект) | Chechen paper (exa) |
|----------|-------------------|---------------------|
| Модель | `facebook/nllb-200-distilled-600M` | то же |
| LR | `2e-5` | `1e-4` |
| Epochs | `3` | `9` |
| Batch | `8` × grad_accum `2` | `64` (effective) |
| Max length | `256` | `128` |
| Optimizer | AdamW (Trainer) | Adafactor |

Для эксперимента с LR как у Chechen:

```powershell
python scripts/train_nllb.py --learning-rate 1e-4 --epochs 5 --batch-size 4 --skip-eval --export-weights
```

## OOM на L4

- `--batch-size 4`
- `--max-train-samples 50000` (подвыборка для отладки)
- `--skip-eval` (быстрее, без eval BLEU в Trainer)

## Resume

```powershell
python scripts/train_nllb.py --resume-from-checkpoint checkpoints/nllb-ru-ab-finetuned/checkpoint-500 --export-weights
```

## Ожидаемое время

~178k пар × 2 направления ≈ 356k строк, 3 эпохи, batch 8 на L4: **несколько часов**.

## После fine-tune

1. Dev BLEU должен быть **> 5.2** (copy baseline) и **>> 2.5** (smoke).
2. Пересобрать `submission.zip` — веса уже в `weights/` при `--export-weights`.
3. Сабмит #2 на https://contest.yandex.ru/
