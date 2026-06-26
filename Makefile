.PHONY: example-input official-examples prepare-parallel eval-dev-bleu probe-nllb probe-nllb-zeroshot download-nllb train-nllb-dry download-weights docker-build docker-smoke validate package package-dry preflight eval-bleu test benchmark-pickle compliance train-nllb-dry-run

example-input:
	python scripts/create_example_input.py

official-examples:
	python scripts/copy_official_examples.py

prepare-parallel:
	python scripts/prepare_parallel.py

eval-dev-bleu:
	python scripts/eval_dev_bleu.py

eval-dev-copy:
	python scripts/eval_dev_bleu.py --hypothesis data/dev-copy-baseline.json

probe-nllb:
	python scripts/probe_nllb_support.py

probe-nllb-zeroshot:
	python scripts/probe_nllb_zeroshot.py --sample-size 100

train-nllb:
	python scripts/train_nllb.py --export-weights

train-nllb-smoke:
	python scripts/train_nllb.py --max-train-samples 512 --max-dev-samples 64 --epochs 1 --batch-size 2 --skip-eval --export-weights

export-nllb-weights:
	python scripts/export_nllb_weights.py

eval-nllb-dev:
	python scripts/eval_nllb_dev.py --limit 100

compare-dev-models:
	python scripts/compare_dev_models.py --limit 100

benchmark-nllb:
	python scripts/run_nllb_benchmark.py --limit 50

train-nllb-gpu:
	powershell -ExecutionPolicy Bypass -File scripts/train_nllb_gpu.ps1

download-weights:
	python download_weights.py

docker-build:
	docker build -t ru-abkhazian-translator .

docker-smoke: example-input
	powershell -ExecutionPolicy Bypass -File scripts/smoke_docker.ps1

local-smoke:
	powershell -ExecutionPolicy Bypass -File scripts/local_smoke.ps1

validate:
	python scripts/validate_output.py --input data/example-input.pickle --output out/output.json

repackage-after-train:
	powershell -ExecutionPolicy Bypass -File scripts/repackage_after_train.ps1

package:
	python scripts/package_submission.py

package-dry:
	python scripts/package_submission.py --dry-run

preflight:
	python scripts/preflight_submission.py

eval-bleu:
	python scripts/eval_bleu.py --hypothesis out/output.json --reference data/official-example-output.json --report-per-item

test:
	python -m unittest discover -s tests -v

benchmark-pickle:
	python scripts/benchmark_timing.py

compliance:
	python scripts/check_compliance.py

train-nllb-dry-run:
	python scripts/train_nllb.py --dry-run --max-train-samples 64 --max-dev-samples 16

pack-colab:
	python scripts/pack_for_colab.py

colab-finetune:
	@echo "Run on GPU (Colab): open training/colab_finetune.ipynb"
	python scripts/colab_finetune.py
