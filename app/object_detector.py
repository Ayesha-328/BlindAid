from ultralytics import YOLO
import torch
import numpy as np

class ObjectDetector:
    """
    Lightweight wrapper around ultralytics YOLO model.
    - detect_objects(frame) -> (detections, annotated_frame)
      where detections = list of dicts: {'label': str, 'conf': float, 'bbox': [x1,y1,x2,y2]}
      and annotated_frame is a numpy ndarray with boxes/labels drawn.
    """

    def __init__(self, model_path: str = "yolov8n.pt", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔍 Loading YOLO model ({model_path}) on {self.device}...")
        self.model = YOLO(model_path)
        try:
            self.names = self.model.model.names  # type: ignore
        except Exception:
            self.names = self.model.names

    def detect_objects(self, frame, conf_threshold: float = 0.3):
        results = self.model(frame, verbose=False)[0]

        detections = []
        if hasattr(results, "boxes") and results.boxes is not None:
            boxes = results.boxes
            xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.array(boxes.xyxy)
            confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.array(boxes.conf)
            cls_ids = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes.cls, "cpu") else np.array(boxes.cls).astype(int)

            for b, c, cid in zip(xyxy, confs, cls_ids):
                if c < conf_threshold:
                    continue
                x1, y1, x2, y2 = map(float, b)
                label = self.names.get(cid, str(cid))
                detections.append({
                    "label": label,
                    "conf": float(c),
                    "bbox": [x1, y1, x2, y2]
                })

        try:
            annotated = results.plot()
            if annotated is not None and annotated.ndim == 3 and annotated.shape[2] == 3:
                annotated = annotated[:, :, ::-1]  # RGB -> BGR
        except Exception:
            annotated = frame

        return detections, annotated

    def evaluate(self, data_yaml: str = "coco.yaml"):
        """
        Evaluate the model on a validation dataset.
        data_yaml: Path to dataset YAML file (COCO format) with train/val split.

        Returns:
            metrics: dictionary with mAP, precision, recall, etc.
        """
        print(f"📊 Evaluating YOLO model on validation set: {data_yaml}")
        results = self.model.val(data=data_yaml)
        # results is a dict with keys: 'metrics', 'fitness', 'names', 'confusion_matrix'
        metrics = {}
        if hasattr(results, "metrics"):
            metrics = results.metrics
        elif isinstance(results, dict) and "metrics" in results:
            metrics = results["metrics"]

        # Print key metrics
        print("✅ Validation Metrics:")
        print(f"  Precision: {metrics.get('P', 'N/A'):.4f}")
        print(f"  Recall   : {metrics.get('R', 'N/A'):.4f}")
        print(f"  mAP@0.5 : {metrics.get('mAP_0.5', 'N/A'):.4f}")
        print(f"  mAP@0.5:0.95 : {metrics.get('mAP_0.5:0.95', 'N/A'):.4f}")

        return metrics
