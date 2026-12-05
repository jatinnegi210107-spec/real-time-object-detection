import cv2

from src.detector import ObjectDetector


def main():

    print("Starting Real-Time Object Detection System")

    # Initialize detector
    detector = ObjectDetector()

    # Test image
    image_url = "https://ultralytics.com/images/bus.jpg"

    # Perform detection
    image, detections = detector.detect(image_url)

    # Print results
    print("\nDetected Objects:")

    for item in detections:
        print(
            f"{item['object']} - "
            f"{item['confidence']:.2%}"
        )

    # Save output image
    cv2.imwrite("outputs/detected_image.jpg", image)

    print("\nDetection completed!")
    print("Output saved successfully.")


if __name__ == "__main__":
    main()