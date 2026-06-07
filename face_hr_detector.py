import os
import time
import cv2
import numpy as np
from scipy.signal import butter, filtfilt
from fuzzy_quality import FuzzyQualityEvaluator
from ml_quality_model import MLQualityModel


class FaceHRDetector:
    def __init__(self, buffer_size=250, sample_rate=30):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.buffer_size = buffer_size
        self.sample_rate = sample_rate
        self.green_buffer = []
        self.time_buffer = []
        self.quality_evaluator = FuzzyQualityEvaluator()
        self.ml_model = MLQualityModel()

    def _bandpass_filter(self, signal):
        nyquist = 0.5 * self.sample_rate
        low = 0.7 / nyquist
        high = 4.0 / nyquist
        b, a = butter(2, [low, high], btype="band")
        return filtfilt(b, a, signal)

    def _extract_signal(self, roi):
        green = roi[:, :, 1].astype(np.float32)
        return np.mean(green, axis=(0, 1))

    def _find_peak_frequency(self, signal):
        n = len(signal)
        window = np.hamming(n)
        signal = signal - np.mean(signal)
        spectrum = np.abs(np.fft.rfft(signal * window))
        freqs = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)
        valid = (freqs >= 0.8) & (freqs <= 3.5)
        if not np.any(valid):
            return None, 0.0
        spec = spectrum[valid]
        freqs = freqs[valid]
        peak_idx = np.argmax(spec)
        peak_freq = freqs[peak_idx]
        strength = spec[peak_idx] / (np.sum(spec) + 1e-6)
        return peak_freq, float(strength)

    def _compute_metrics(self, signal, peak_strength):
        signal_std = float(np.std(signal))
        motion = float(np.mean(np.abs(np.diff(signal))))
        return signal_std, peak_strength, motion

    def process(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(120, 120))
        if len(faces) == 0:
            self.green_buffer.clear()
            self.time_buffer.clear()
            return None

        x, y, w, h = faces[0]
        face_roi = frame[y : y + h, x : x + w]
        signal_value = self._extract_signal(face_roi)
        self.green_buffer.append(signal_value)
        self.time_buffer.append(time.time())

        if len(self.green_buffer) < 80:
            return None

        if len(self.green_buffer) > self.buffer_size:
            self.green_buffer.pop(0)
            self.time_buffer.pop(0)

        signal = np.array(self.green_buffer)
        signal = self._bandpass_filter(signal)
        peak_freq, peak_strength = self._find_peak_frequency(signal)
        if peak_freq is None or peak_strength < 0.05:
            return None

        bpm = peak_freq * 60.0
        signal_std, _, motion = self._compute_metrics(signal, peak_strength)
        features = [signal_std, peak_strength, motion]
        quality = self.quality_evaluator.evaluate(signal_std, peak_strength, motion)
        confidence = self.ml_model.predict_quality(features)

        combined_quality = float((quality * 0.6) + (confidence * 0.4))
        if combined_quality < 0.6:
            return None

        return (x, y, w, h), bpm, peak_freq, combined_quality, confidence
