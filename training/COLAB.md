# Fine-tune на GPU (Google Colab)

Локально CUDA нет — полный fine-tune запускайте в Colab (T4/L4 достаточно).

## 1. Подготовка zip (локально)

```powershell
make pack-colab
# → training/ru-abkhazian-colab.zip (~218 MB)
```

## 2. Colab

Откройте **`training/colab_finetune.ipynb`** (или загрузите в Colab).

Runtime → **Change runtime type** → **T4 GPU**.

В ячейке upload загрузите `ru-abkhazian-colab.zip`.

## 3. Ячейки (по порядку, если без notebook)

```python
# Установка
!pip install -q "transformers>=5.5.0" "accelerate>=1.1.0" sentencepiece sacrebleu datasets huggingface_hub
```

```python
# Загрузите zip репозитория (dataset/, scripts/, src/) или клонируйте с диска
from google.colab import files
# files.upload()  # ru-abkhazian-translator.zip
# !unzip -q ru-abkhazian-translator.zip -d /content
%cd /content/ru-abkhazian-translator
```

```python
# Данные: загрузите dataset/ab-ru-parallel.csv или выполните prepare_parallel
!python scripts/prepare_parallel.py
```

```python
# Полный fine-tune (~несколько часов на T4)
!python scripts/train_nllb.py \
  --epochs 3 \
  --batch-size 8 \
  --skip-eval \
  --export-weights
```

```python
# Dev BLEU
!python scripts/eval_nllb_dev.py --limit 500
```

```python
# Скачать weights для локальной упаковки
!zip -r weights-export.zip weights/
from google.colab import files
files.download("weights-export.zip")
```

## 3. Локально после скачивания weights

```powershell
# распаковать weights-export.zip в ru-abkhazian-translator/weights/
make repackage-after-train
make docker-smoke
```

Цель dev BLEU: **> 5.2** (copy baseline), ориентир **>> 10** после 3 эпох.
