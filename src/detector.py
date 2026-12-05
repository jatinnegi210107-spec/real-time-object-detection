import torch
import cv2
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path="yolo11n.pt", confidence=0.25):

        # Select GPU if available
        self.device = 0 if torch.cuda.is_available() else "cpu"

        # Set confidence threshold
        self.confidence = confidence

        # Load YOLO model
        self.model = YOLO(model_path)

        print("YOLO model loaded successfully!")
        print("Using device:", self.device)

    def detect(self, image_path):

        # Run object detection
        results = self.model.predict(
            source=image_path,
            conf=self.confidence,
            device=self.device,
            verbose=False
        )

        # Get detection result
        result = results[0]

        # Draw bounding boxes
        annotated_image = result.plot()

        # Store detected objects
        detections = []

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            object_name = self.model.names[class_id]

            detections.append({
                "object": object_name,
                "confidence": round(confidence, 3)
            })

        return annotated_image, detections