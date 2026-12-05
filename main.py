from src.detector import ObjectDetector


def main():

    print("REAL-TIME OBJECT DETECTION & TRACKING")

    detector = ObjectDetector(
        model_path="yolo11n.pt",
        confidence=0.25
    )

    video_path = "datasets/test_video.mp4"

    detector.track_video(
        video_path=video_path,
        output_path="outputs/tracked_video.mp4",
        show=True
    )


if __name__ == "__main__":
    main()