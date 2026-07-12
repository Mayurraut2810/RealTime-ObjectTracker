"""
detector.py
-----------
Thin wrapper around a pre-trained YOLO model (Ultralytics YOLOv8) that turns
a raw video frame into a list of detections ready for the tracker.
"""

from ultralytics import YOLO


class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.4, classes=None, device=None):
        """
        model_path: path or name of a pre-trained YOLO checkpoint. Ultralytics
            auto-downloads standard weights (e.g. 'yolov8n.pt', 'yolov8s.pt')
            the first time they're used.
        conf_threshold: minimum detection confidence to keep.
        classes: optional list of COCO class ids to restrict detection to
            (e.g. [0] for 'person' only). None = detect all 80 COCO classes.
        device: 'cpu', 'cuda', 'mps', or None to let Ultralytics choose.
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.classes = classes
        self.device = device
        self.class_names = self.model.names  # {id: name}

    def detect(self, frame):
        """
        Runs detection on a single BGR frame (as read by OpenCV).
        Returns a list of dicts: {'bbox': [x1,y1,x2,y2], 'score': float,
                                   'class_id': int, 'class_name': str}
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )

        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                score = float(box.conf[0])
                class_id = int(box.cls[0])
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'score': score,
                    'class_id': class_id,
                    'class_name': self.class_names.get(class_id, str(class_id)),
                })
        return detections
