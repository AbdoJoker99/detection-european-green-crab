from ultralytics import YOLO
import cv2

class CrabDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect(self, frame):
        """
        Run inference on the frame and return detections.
        Returns all detections with confidence > 0.6.
        """
        results = self.model(frame, conf=0.6)

        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()
                class_name = result.names[cls]

                detections.append({
                    'class': class_name,
                    'confidence': conf,
                    'bbox': xyxy.astype(int)
                })

        return detections
