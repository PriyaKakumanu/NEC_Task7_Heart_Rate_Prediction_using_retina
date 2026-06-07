import argparse
import os
import sys
import cv2
from face_hr_detector import FaceHRDetector


def parse_args():
    parser = argparse.ArgumentParser(description="Webcam face pulse detection using OpenCV and fuzzy quality evaluation")
    parser.add_argument("--device", type=int, default=0, help="Webcam device index")
    parser.add_argument("--width", type=int, default=640, help="Camera frame width")
    parser.add_argument("--height", type=int, default=480, help="Camera frame height")
    return parser.parse_args()


def main():
    args = parse_args()
    detector = FaceHRDetector()

    cap = cv2.VideoCapture(args.device)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print("Error: Could not open webcam. Check the device index.")
        sys.exit(1)

    print("Webcam opened. Press 'q' to quit.")
    print("Waiting for a face to be detected...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.process(frame)
        if result is not None:
            bbox, bpm, freq_hz, quality, confidence = result
            x, y, w, h = bbox
            label = f"HR: {bpm:.1f} bpm | Freq: {freq_hz:.2f} Hz | Quality: {quality:.2f}"
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            print(f"Detected face. Heart rate: {bpm:.1f} bpm, Frequency: {freq_hz:.2f} Hz, Signal quality: {quality:.2f}, Confidence: {confidence:.2f}")
        else:
            cv2.putText(frame, "Searching for face...", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.imshow("Heartbeat Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
