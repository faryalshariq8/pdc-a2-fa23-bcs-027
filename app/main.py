"""FastAPI service for the Food-101 classifier (FA23-BCS-027)."""
import io, json, os
from pathlib import Path

import torch, torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms as T

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

ck = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=False)
CLASSES = ck["classes"]
model = torchvision.models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ck["state_dict"])
model.eval()
torch.set_num_threads(max(1, os.cpu_count() or 1))

# must match TEST_TF in kaggle/train.py
TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

app = FastAPI(title="Food-101 classifier")


@app.get("/")
def root():
    return {"status": "ok", "model_version": METRICS["model_version"]}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="field 'image' must be an image file")
    with torch.inference_mode():
        probs = model(TF(img).unsqueeze(0)).softmax(1)[0]
    conf, idx = probs.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
