# Соответствие zadanie.md и plan.md

Обновлено после аудита репозитория `ru-abkhazian-translator`.

## zadanie.md — требования контеста

| Требование | Статус | Примечание |
|------------|--------|------------|
| Zip: Dockerfile, solution.py, weights/ | OK | `submission.zip`, плоский корень |
| config.json, tokenizer, model weights | OK | NLLB в `weights/` |
| input.pickle → output.json, все rid | OK | `validate_output.py`, `io_utils` |
| BLEU sacrebleu, mean sentence | OK | `effective_order=True` |
| Без преамбул в переводе | OK | `postprocess.py` |
| Docker offline, веса в образе | OK | env + `download_weights.py` |
| Образ <20 GB | OK | ~5.7 GB (smoke weights) |
| ≤30 мин на 515 (L4) | WARN | Нужна проверка на GPU; CPU ~30+ мин |
| Yandex base image | OK | `cr.yandex/.../pytorch` |
| Алфавит ӷ…џ…ҧ | OK | regex в dataset/postprocess |

**Не выполнено по качеству (не блокирует формат):** полный fine-tune на 178k → BLEU выше copy-baseline (5.2) и лидера (17.6). Текущие веса — smoke-обучение (32 пары).

## plan.md — дни 1–7

| День | Статус | Примечание |
|------|--------|------------|
| 1 Скелет, Docker, BLEU, benchmark pickle | OK | `make benchmark-pickle` → `data/benchmark-515.pickle` |
| 2 Параллельный корпус, dev holdout | OK | `data/train-parallel.jsonl`, `dev-holdout.json` |
| 2 Back-translation (опц.) | SKIP | `scripts/backtranslate_mono.py` — заглушка, нужен GPU/корпус |
| 3 Dry-run train, export | OK | smoke на CPU |
| 4 Full GPU fine-tune | FAIL (локально) | CUDA нет; запуск: `training/COLAB.md` или `python scripts/colab_finetune.py` на GPU |
| 5 Batching, timing, compare | OK | `nllb_inference_utils`, benchmarks |
| 5 NLLB vs Gemma dev | WARN | `compare_dev_models.py` — Gemma если есть веса |
| 6 1.3B / ensemble / QLoRA | SKIP | опционально по плану |
| 7 package, preflight, Playwright | OK | `preflight`, чеклист contest |

## Следующие действия (критичные для балла)

1. GPU: `make train-nllb-gpu` → `make repackage-after-train` → `make package`
2. `make eval-nllb-dev` на полном dev holdout
3. На L4: `make benchmark-nllb` с `data/benchmark-515.pickle`, убедиться <30 мин

## Команды проверки

```powershell
make test
make benchmark-pickle
python scripts/check_compliance.py
make preflight
make package-dry
```
