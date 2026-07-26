FROM python:3.10-slim

WORKDIR /app

# --extra-index-url pulls the CPU-only PyTorch wheel (much smaller than
# the default CUDA build) while still resolving every other pin from
# requirements.txt normally.
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Source + trained artifacts only -- data/ is intentionally not copied in
# (see .dockerignore). Serving reads exclusively from artifacts/
# (gru_model.pt, id_maps.pkl, serving_bundle.pkl); see src/recommend.py.
COPY src/ src/
COPY app/ app/
COPY config.yaml .
COPY artifacts/ artifacts/

EXPOSE 8000

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
