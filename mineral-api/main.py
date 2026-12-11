from contextlib import asynccontextmanager
import io
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import torch
import torchvision.models as models
import torchvision.transforms as transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "mineral_resnet18_v2.pth"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", 10 * 1024 * 1024))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
class_names = []

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_mineral_model():
    """Load the ResNet50 mineral classification checkpoint and label map."""
    global model, class_names
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model weights not found: {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    raw_labels = checkpoint.get("idx_to_label")
    if not isinstance(raw_labels, dict) or not raw_labels:
        raise RuntimeError("Checkpoint is missing its idx_to_label mapping.")

    ordered_labels = []
    for index in range(len(raw_labels)):
        label = raw_labels.get(index, raw_labels.get(str(index)))
        if label is None:
            raise RuntimeError(f"Missing label for class index {index}.")
        ordered_labels.append(str(label).strip())

    # Checkpoint fc layer has 2048 input features (ResNet50), despite filename.
    candidate = models.resnet50(weights=None)
    candidate.fc = torch.nn.Linear(candidate.fc.in_features, len(ordered_labels))
    candidate.load_state_dict(state_dict, strict=True)
    candidate.to(device)
    candidate.eval()

    model = candidate
    class_names = ordered_labels


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_mineral_model()
    yield


app = FastAPI(title="MineralID Nigeria API", version="2.1.0", lifespan=lifespan)

_origins = os.getenv("FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
allowed_origins = [origin.strip() for origin in _origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"name": "MineralID Nigeria API", "status": "ok", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "loading",
        "model_loaded": model is not None,
        "classes": len(class_names),
        "device": str(device),
    }


@app.post("/identify")
async def identify(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Mineral identification model is not ready.")

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload a valid image file.")

    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large. Maximum size is 10 MB.")

    try:
        with Image.open(io.BytesIO(contents)) as source:
            image = source.convert("RGB")
            image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid supported image.")

    tensor = transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        top_k = min(3, len(class_names))
        scores, indices = torch.topk(probs, top_k)

    results = []
    for score, index in zip(scores, indices):
        name = class_names[index.item()].strip().title()
        if name.lower() == "flourite":
            name = "Fluorite"
        results.append({
            "name": name,
            "confidence": round(score.item() * 100, 1),
        })

    return {"results": results}
