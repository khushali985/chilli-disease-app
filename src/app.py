import torch
import cv2
import os
import numpy as np
import uuid
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from torchvision import transforms
from PIL import Image

from src.model_resnet import ChilliDiseaseResNet
from src.gradcam import GradCAM
from src.gradcam_utils import overlay_heatmap
from src.treatments import TREATMENTS
from src.config import *
from fastapi.staticfiles import StaticFiles

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model
model = ChilliDiseaseResNet(num_classes=NUM_CLASSES).to(DEVICE)
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
model.eval()

# Grad-CAM target
target_layer = model.model.layer4[-1]
gradcam = GradCAM(model, target_layer)

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


@app.get("/", response_class=HTMLResponse)
def home():
    return open("templates/index.html", encoding="utf-8").read()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # -------- Prediction (NO gradients) --------
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)
        warning = None
        if confidence.item() < 0.75:
            warning = "⚠️ Low confidence prediction. Please consult an agriculture expert."


    disease = CLASS_NAMES[pred.item()]

    # -------- Grad-CAM (WITH gradients) --------
    img_tensor.requires_grad_(True)
    cam = gradcam.generate(img_tensor, pred.item())

    img_np = np.array(image.resize((224, 224)))
    heatmap = overlay_heatmap(img_np, cam)

    filename = f"{uuid.uuid4()}.jpg"
    save_path = f"static/outputs/{filename}"
    cv2.imwrite(save_path, heatmap)

    return {
        "disease": disease,
        "confidence": round(confidence.item(), 3),
        "warning": warning,
        "treatment_en": TREATMENTS[disease]["en"],
        "treatment_gu": TREATMENTS[disease]["gu"],
        "heatmap_url": f"/static/outputs/{filename}"
    }
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))  # Render provides PORT
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)