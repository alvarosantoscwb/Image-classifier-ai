from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import torch
from train import CNN
from utils import load_image, predict as run_predict, predict_top5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = Path(__file__).parent / "model" / "cifar10_cnn.pth"

app = FastAPI(title="Classificador de Imagens API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None

@app.on_event("startup")
def startup():
    global model
    if MODEL_PATH.exists():
        model = CNN().to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
        model.eval()
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print("No trained model found. Run train.py first.")

@app.get("/")
def read_root():
    return {"message": "Image Classifier API is running. POST an image to /predict"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return {"error": "Model not loaded. Train the model first."}
    image_bytes = await file.read()
    tensor = load_image(image_bytes).to(DEVICE)
    label, confidence = run_predict(model, tensor)
    top5 = predict_top5(model, tensor)
    return {
        "filename": file.filename,
        "predicted_class": label,
        "confidence": round(confidence, 4),
        "top5": top5,
    }
