# Image Classifier - AI Portfolio Project

A complete image classification system using PyTorch (CNN) and Node.js.

## Architecture

```
                       ┌──────────────┐
                       │   Browser    │
                       └──────┬───────┘
                              │ HTTP
                       ┌──────▼───────┐
                       │  Node.js     │  Port 3000
                       │  (Express)   │
                       └──────┬───────┘
                              │ HTTP
                       ┌──────▼───────┐
                       │  Python      │  Port 8000
                       │  (FastAPI)   │
                       └──────┬───────┘
                              │
                       ┌──────▼───────┐
                       │  PyTorch     │
                       │  Model (CNN) │
                       └──────────────┘
```

## Dataset

Uses [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) — 60,000 32×32 color images in 10 classes:
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Model

Convolutional Neural Network (CNN) with:
- 3 convolutional blocks (Conv2D → ReLU → BatchNorm → MaxPool → Dropout)
- 2 fully connected layers
- ~80-85% accuracy on CIFAR-10 test set

## How to Run

### 1. Train the model
```bash
cd python
pip install -r requirements.txt
python train.py
```

### 2. Start the Python API
```bash
cd python
uvicorn app:app --reload --port 8000
```

### 3. Start the Node.js server
```bash
npm install
npm start
```

### 4. Test a prediction
```bash
curl -X POST http://localhost:8000/predict -F "file=@image.jpg"
# or via Node.js:
curl -X POST http://localhost:3000/api/predict -F "image=@image.jpg"
```

## Project Structure

```
├── index.js              # Node.js API server
├── package.json
├── python/
│   ├── app.py            # FastAPI server (model inference)
│   ├── train.py          # Model training script
│   ├── predict.py        # CLI prediction script
│   ├── utils.py          # Shared utilities
│   ├── requirements.txt
│   └── model/            # Saved model weights
├── data/                 # CIFAR-10 dataset (auto-downloaded)
├── uploads/              # Temporary uploads
└── README.md
```

## Portfolio Notes

This project demonstrates:
- **Computer Vision**: CNN architecture, image classification
- **PyTorch**: Model definition, training loop, GPU support
- **API Design**: FastAPI + Express microservices
- **DevOps**: pip + npm dependency management
- **Git**: Clean project structure for version control
