# Contest submission checklist (contest.yandex.ru)

**Текущий артефакт:** `submission.zip` (~2.29 GB) — smoke NLLB, готов к загрузке как попытка #2 (BLEU вырастет после полного GPU fine-tune).

Verified via Playwright (2026-05-25): landing page loads at https://contest.yandex.ru/

## Before upload

- [ ] `python scripts/preflight_submission.py` — PREFLIGHT PASSED
- [ ] `python scripts/package_submission.py` → `submission.zip`
- [ ] Zip is **flat**: `Dockerfile`, `solution.py`, `weights/` at root (no double folder)
- [ ] Uncompressed size < 20 GB (NLLB ~2.3 GB + base image ~6 GB)
- [ ] `weights/model_backend.json` → `"backend": "nllb"`
- [ ] Docker smoke: `make docker-smoke` or `make local-smoke`

## On contest.yandex.ru

- [ ] Log in to Yandex account with contest access
- [ ] Open task **«Русско-Абхазский переводчик»**
- [ ] Upload `submission.zip` (4 attempts / 24 h per zadanie.md)
- [ ] Wait for checker (515 items, ≤30 min limit on L4 GPU)

## Post-submit

- [ ] Save attempt score (mean sentence BLEU)
- [ ] If BLEU < copy baseline (~5.2): verify weights exported after **full** GPU fine-tune
- [ ] If timeout: reduce `num_beams` or increase `INFERENCE_BATCH_SIZE` on L4
