# Official Yandex contest base.
FROM cr.yandex/crp2q2b12lka2f8enigt/pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TRANSLATOR_BACKEND=nllb \
    INFERENCE_BATCH_SIZE=8

RUN pip3 install --no-cache-dir \
    "accelerate" \
    "sentencepiece" \
    "transformers==5.5.0"

WORKDIR /workspace
COPY . .

ENTRYPOINT ["python3", "solution.py"]
