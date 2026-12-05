
from src.detector import ObjectDetector


def main():

    print("STARTING LIVE WEBCAM DETECTION")

    detector = ObjectDetector(
        model_path="yolo11n.pt",
        confidence=0.25
    )

    detector.detect_webcam(
        camera_index=0,
        save_output=False
    )


if __name__ == "__main__":
    main()

