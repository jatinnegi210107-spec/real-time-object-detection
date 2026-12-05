
import torch
import cv2
import os
import time
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path="yolo11n.pt", confidence=0.25):

        # Select GPU if available
        self.device = 0 if torch.cuda.is_available() else "cpu"

        self.confidence = confidence

        # Load YOLO model
        self.model = YOLO(model_path)

        print("YOLO model loaded successfully!")
        print("Using device:", self.device)

    def detect(self, image_path):

        # Image detection
        results = self.model.predict(
            source=image_path,
            conf=self.confidence,
            device=self.device,
            verbose=False
        )

        result = results[0]
        annotated_image = result.plot()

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

    def detect_video(
        self,
        video_path,
        output_path="outputs/detected_video.mp4",
        show=True
    ):

        # Open input video
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise FileNotFoundError(
                f"Cannot open video: {video_path}"
            )

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0 or fps > 120:
            fps = 30.0

        # Create output directory
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        # Create output video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create output video")

        frame_count = 0

        try:
            while True:

                # Read next frame
                success, frame = cap.read()

                if not success:
                    break

                start_time = time.perf_counter()

                # Run YOLO detection
                results = self.model.predict(
                    source=frame,
                    conf=self.confidence,
                    device=self.device,
                    verbose=False
                )

                # Draw bounding boxes
                annotated_frame = results[0].plot()

                # Calculate processing FPS
                elapsed = time.perf_counter() - start_time
                processing_fps = 1.0 / max(elapsed, 1e-9)

                # Display FPS on frame
                cv2.putText(
                    annotated_frame,
                    f"FPS: {processing_fps:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                # Save processed frame
                writer.write(annotated_frame)

                frame_count += 1

                # Display video
                if show:
                    cv2.imshow(
                        "YOLO11 Video Detection",
                        annotated_frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

        print("Video processing completed!")
        print("Frames processed:", frame_count)
        print("Output saved at:", output_path)

        return output_path
