import torch
import sys
from pathlib import Path
from train import CNN
from utils import load_image, predict as run_predict

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = Path(__file__).parent / "model" / "cifar10_cnn.pth"

def load_model():
    model = CNN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    return model

def predict_image(image_path: str) -> tuple[str, float]:
    model = load_model()
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    tensor = load_image(image_bytes).to(DEVICE)
    return run_predict(model, tensor)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    label, confidence = predict_image(sys.argv[1])
    print(f"Predicted: {label} ({confidence:.2%})")
