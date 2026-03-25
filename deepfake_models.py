import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
from transformers import pipeline

class Meso4(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 8, 5, padding=2)
        self.bn2 = nn.BatchNorm2d(8)
        self.conv3 = nn.Conv2d(8, 16, 5, padding=2)
        self.bn3 = nn.BatchNorm2d(16)
        self.conv4 = nn.Conv2d(16, 16, 5, padding=2)
        self.bn4 = nn.BatchNorm2d(16)
        self.fc1 = nn.Linear(1024, 16)
        self.fc2 = nn.Linear(16, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.LeakyReLU(0.1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.pool(self.relu(self.bn4(self.conv4(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        return self.sigmoid(self.fc2(x))

class DeepfakeDetector:
    def __init__(self, mesonet_weights_path: str = None, use_ai_detector: bool = True):
        self.device = torch.device("cpu")
        self.mesonet = Meso4().to(self.device)
        self.mesonet.eval()
        
        if mesonet_weights_path:
            try:
                state_dict = torch.load(mesonet_weights_path, map_location=self.device)
                self.mesonet.load_state_dict(state_dict, strict=True)
            except Exception as e:
                print(f"Failed to load MesoNet weights: {e}")
                
        self.use_ai = use_ai_detector
        self.ai_detector = None
        if self.use_ai:
            try:
                self.ai_detector = pipeline("image-classification", model="Organika/sdxl-detector", device=-1)
            except Exception as e:
                print(f"Failed to load AI Detector: {e}")

    def preprocess_mesonet(self, frame: np.ndarray) -> torch.Tensor:
        face = cv2.resize(frame.copy(), (128, 128))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = face.astype(np.float32) / 255.0
        face = np.transpose(face, (2, 0, 1))
        return torch.FloatTensor(face).unsqueeze(0).to(self.device)

    def analyze_mesonet(self, frame: np.ndarray) -> dict:
        tensor = self.preprocess_mesonet(frame)
        with torch.no_grad():
            output = self.mesonet(tensor)
        score = float(output.item())
        return {
            "score": score,
            "is_deepfake": score > 0.5,
            "confidence": abs(score - 0.5) * 2
        }

    def analyze_ai_generated(self, frame: np.ndarray) -> dict:
        if not self.use_ai or not self.ai_detector:
            return {"score": 0.0, "is_ai_generated": False}
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        results = self.ai_detector(pil_img)
        ai_score = 0.0
        for r in results:
            label = r["label"].lower()
            if "ai" in label or "fake" in label or "sdxl" in label or "generated" in label:
                ai_score = float(r["score"])
                break
            elif "real" in label or "human" in label or "photo" in label:
                ai_score = 1.0 - float(r["score"])
                break
        return {
            "score": ai_score,
            "is_ai_generated": ai_score > 0.5,
            "raw": results
        }
