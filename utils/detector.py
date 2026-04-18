import os
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO

class YOLOModel:
    def __init__(self, model_path="model/best.pt", labels_path="model/labels.txt"):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Loading YOLO model on {self.device}...")
        self.model = YOLO(model_path)
        
        # Read labels
        self.labels = {}
        if os.path.exists(labels_path):
            with open(labels_path, 'r') as f:
                lines = f.read().splitlines()
                for idx, line in enumerate(lines):
                    if line.strip():
                        self.labels[idx] = line.strip()
        else:
            print(f"Warning: Labels file {labels_path} not found.")

    def predict(self, image, conf_threshold=0.25):
        """
        Run inference on an image.
        Returns a list of structured detections.
        """
        # Run inference
        results = self.model.predict(image, device=self.device, conf=conf_threshold, verbose=False)
        
        detections = []
        if len(results) > 0:
            boxes = results[0].boxes
            for box in boxes:
                # box.xyxy[0] yields [x1, y1, x2, y2]
                b = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.labels.get(cls_id, f"class_{cls_id}")
                
                detections.append({
                    "box": b,
                    "confidence": conf,
                    "class_id": cls_id,
                    "class_name": cls_name
                })
        return detections
