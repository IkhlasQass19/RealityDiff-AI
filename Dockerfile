FROM python:3.12-slim-bookworm
ARG WITH_MODELS=false
ARG WITH_LOCAL_VLM=false
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    REALITYDIFF_DATA_DIR=/var/lib/realitydiff HOME=/home/rd OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/* && groupadd --gid 10001 rd \
    && useradd --create-home --uid 10001 --gid rd rd && install -d -o rd -g rd /var/lib/realitydiff
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$WITH_MODELS" = true ] || [ "$WITH_LOCAL_VLM" = true ]; then \
         pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url "$TORCH_INDEX_URL"; fi \
    && if [ "$WITH_MODELS" = true ]; then pip install --no-cache-dir -r requirements-models.txt; fi \
    && if [ "$WITH_LOCAL_VLM" = true ]; then pip install --no-cache-dir -r requirements-vlm.txt; fi
COPY --chown=rd:rd realitydiff ./realitydiff
USER rd
EXPOSE 8000
CMD ["uvicorn", "realitydiff.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
