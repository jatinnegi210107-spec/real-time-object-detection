
from src.detector import ObjectDetector


def main():

    print("======================================")
    print(" REAL-TIME OBJECT DETECTION SYSTEM")
    print("======================================")

    # Initialize detector
    detector = ObjectDetector(
        model_path="yolo11n.pt",
        confidence=0.25
    )

    # Input video
    video_path = "datasets/test_video.mp4"

    # Output video
    output_path = "outputs/detected_video.mp4"

    # Perform video detection
    detector.detect_video(
        video_path=video_path,
        output_path=output_path,
        show=True
    )


if __name__ == "__main__":
    main()

