from dataclasses import dataclass
from typing import List, Tuple
from PIL import Image


@dataclass
class DetectedCrop:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    image: Image.Image


class FoodDetector:
    def __init__(self, model_name: str = "yolov8n.pt", conf_threshold: float = 0.35):
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self._model = None

    def _load_model(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self.model_name)
        return self._model

    def detect_and_crop(self, image: Image.Image, pad_ratio: float = 0.05) -> List[DetectedCrop]:
        rgb = image.convert("RGB")
        width, height = rgb.size
        model = self._load_model()

        results = model.predict(rgb, conf=self.conf_threshold, verbose=False)
        crops: List[DetectedCrop] = []

        for res in results:
            boxes = res.boxes
            if boxes is None:
                continue
            names = res.names or {}
            for box in boxes:
                cls_id = int(box.cls[0].item())
                label = str(names.get(cls_id, cls_id))
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

                pad_x = int((x2 - x1) * pad_ratio)
                pad_y = int((y2 - y1) * pad_ratio)
                cx1 = max(0, x1 - pad_x)
                cy1 = max(0, y1 - pad_y)
                cx2 = min(width, x2 + pad_x)
                cy2 = min(height, y2 + pad_y)

                if cx2 > cx1 and cy2 > cy1:
                    crops.append(
                        DetectedCrop(
                            label=label,
                            confidence=conf,
                            bbox=(cx1, cy1, cx2, cy2),
                            image=rgb.crop((cx1, cy1, cx2, cy2)),
                        )
                    )

        if not crops:
            return [DetectedCrop(label="dish", confidence=1.0, bbox=(0, 0, width, height), image=rgb)]
        return crops
