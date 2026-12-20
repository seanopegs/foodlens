from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


class PortionRegressor:
    def __init__(self, checkpoint_path: Optional[str] = "checkpoints/portion_e8.pt", device: Optional[str] = None):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model: Optional[nn.Module] = None
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._try_load()

    def _build_backbone(self) -> nn.Module:
        backbone = models.efficientnet_b0(weights=None)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 1),
        )
        return backbone

    def _try_load(self) -> None:
        if self.checkpoint_path and self.checkpoint_path.exists():
            model = self._build_backbone()
            state = torch.load(self.checkpoint_path, map_location=self.device)
            state_dict = state.get("model_state_dict", state) if isinstance(state, dict) else state
            model.load_state_dict(state_dict, strict=False)
            model.to(self.device).eval()
            self.model = model

    @torch.inference_mode()
    def predict_grams(self, image: Image.Image, fallback_grams: float = 250.0) -> float:
        if self.model is None:
            return float(fallback_grams)
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        pred = self.model(tensor).squeeze().item()
        return max(10.0, float(pred))
