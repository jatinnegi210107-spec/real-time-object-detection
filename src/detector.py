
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
    
    def track_video(
        self,
        video_path,
        output_path="outputs/tracked_video.mp4",
        show=True
    ):

        # Open input video
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise FileNotFoundError(
                f"Cannot open video: {video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0 or fps > 120:
            fps = 30.0

        os.makedirs(
            os.path.dirname(output_path) or ".",
            exist_ok=True
        )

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

        # Store unique person tracking IDs
        unique_person_ids = set()

        frame_count = 0

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                start_time = time.perf_counter()

                # Perform detection and tracking
                results = self.model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=self.confidence,
                    device=self.device,
                    verbose=False
                )

                result = results[0]

                # Draw bounding boxes and tracking IDs
                annotated_frame = result.plot()

                # Extract tracking information
                if (
                    result.boxes is not None
                    and result.boxes.id is not None
                ):

                    track_ids = (
                        result.boxes.id.int().cpu().tolist()
                    )

                    class_ids = (
                        result.boxes.cls.int().cpu().tolist()
                    )

                    for track_id, class_id in zip(
                        track_ids, class_ids
                    ):

                        class_name = self.model.names[class_id]

                        if class_name == "person":
                            unique_person_ids.add(track_id)

                # Calculate processing FPS
                elapsed = time.perf_counter() - start_time
                processing_fps = 1.0 / max(elapsed, 1e-9)

                # Display information
                cv2.putText(
                    annotated_frame,
                    f"FPS: {processing_fps:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"Unique person tracks: {len(unique_person_ids)}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                writer.write(annotated_frame)

                frame_count += 1

                if show:
                    cv2.imshow(
                        "YOLO11 ByteTrack",
                        annotated_frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

        print("\nTracking completed!")
        print("Frames processed:", frame_count)
        print("Unique person track IDs:", len(unique_person_ids))
        print("Output saved at:", output_path)

        return output_path
    
    def detect_webcam(
        self,
        camera_index=0,
        save_output=False
    ):

        # Open laptop webcam
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        print("Camera opened:", cap.isOpened())

        if not cap.isOpened():
            raise RuntimeError(
                "Could not access webcam. Check camera permissions."
            )

        # Get webcam resolution
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Optional video recording
        writer = None

        if save_output:

            os.makedirs("outputs", exist_ok=True)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                "outputs/webcam_tracking.mp4",
                fourcc,
                20.0,
                (width, height)
            )

            if not writer.isOpened():
                cap.release()
                raise RuntimeError("Could not create webcam output")

        # Store unique person IDs
        unique_person_ids = set()

        print("Webcam started!")
        print("Press Q to quit.")

        try:
            while True:

                # Read webcam frame
                success, frame = cap.read()

                if not success:
                    print("Camera frame not received. Retrying...")
                    continue

                start_time = time.perf_counter()

                # YOLO11 + ByteTrack
                results = self.model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=self.confidence,
                    device=self.device,
                    verbose=False
                )

                result = results[0]

                # Draw boxes and tracking IDs
                annotated_frame = result.plot()

                # Extract tracking IDs
                if (
                    result.boxes is not None
                    and result.boxes.id is not None
                ):

                    track_ids = (
                        result.boxes.id.int().cpu().tolist()
                    )

                    class_ids = (
                        result.boxes.cls.int().cpu().tolist()
                    )

                    for track_id, class_id in zip(
                        track_ids, class_ids
                    ):

                        class_name = self.model.names[class_id]

                        if class_name == "person":
                            unique_person_ids.add(track_id)

                # Calculate FPS
                elapsed = time.perf_counter() - start_time
                fps = 1.0 / max(elapsed, 1e-9)

                # Display FPS
                cv2.putText(
                    annotated_frame,
                    f"FPS: {fps:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                # Display person count
                cv2.putText(
                    annotated_frame,
                    f"Person tracks: {len(unique_person_ids)}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                # Save frame if recording enabled
                if writer is not None:
                    writer.write(annotated_frame)

                # Display webcam
                cv2.imshow(
                    "Real-Time Object Detection",
                    annotated_frame
                )

                # Press Q to exit
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:

            cap.release()

            if writer is not None:
                writer.release()

            cv2.destroyAllWindows()

        print("\nWebcam stopped!")
        print("Unique person track IDs:", len(unique_person_ids))

        if save_output:
            print("Recording saved: outputs/webcam_tracking.mp4")



