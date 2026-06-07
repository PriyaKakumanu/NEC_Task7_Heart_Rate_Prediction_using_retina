# Heartbeat Detection from Webcam Video

This project opens the webcam from the terminal, detects a face in the video stream, and estimates the pulse frequency and heart rate in real time.

## Features

- Webcam live capture via terminal
- Face detection with OpenCV Haar cascades
- Pulse frequency extraction from facial color changes
- Fuzzy logic quality evaluation
- Simple ML quality classifier to validate signal reliability

## Setup

1. Create and activate a Python virtual environment.

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the detector:

```bash
python src\main.py
```

## Notes

- The algorithm uses a fuzzy quality evaluator to improve detection reliability.
- For best results, use good lighting and keep the face stable and centered in the webcam frame.
- Real-world accuracy depends on camera quality and environmental conditions.
