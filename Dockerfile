FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
# CPU-only PyTorch keeps the image small (~1 GB instead of ~5 GB)
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt .
RUN pip install -r requirements.txt
COPY app/ /app/
# model.pt + metrics.json come from the Kaggle run (Jenkins copies them into model/)
COPY model/model.pt model/metrics.json /app/model/
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
