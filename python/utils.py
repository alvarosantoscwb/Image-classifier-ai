import io
import torch
import torchvision.transforms as transforms
from PIL import Image

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

def load_image(image_bytes: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return transform(img).unsqueeze(0)

def predict(model, image_tensor: torch.Tensor) -> tuple[str, float]:
    model.eval()
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        predicted_idx = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_idx].item()
    return CLASSES[predicted_idx], confidence

def predict_top5(model, image_tensor: torch.Tensor) -> list[dict]:
    model.eval()
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top5_indices = torch.topk(probabilities, 5).indices.tolist()
    return [
        {"class": CLASSES[idx], "confidence": round(probabilities[idx].item(), 4)}
        for idx in top5_indices
    ]
