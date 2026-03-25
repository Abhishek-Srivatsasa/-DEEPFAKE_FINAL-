import cv2
import numpy as np
import logging

class CameraInjectionDetector:
    def __init__(self, max_buffer: int = 10, noise_threshold: float = 0.8, entropy_threshold: float = 7.85):
        self.frame_buffer = []
        self.max_buffer = max_buffer
        self.noise_threshold = noise_threshold
        self.entropy_threshold = entropy_threshold

    def add_frame(self, frame: np.ndarray):
        if frame is None or frame.size == 0:
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.frame_buffer.append(gray)
        if len(self.frame_buffer) > self.max_buffer:
            self.frame_buffer.pop(0)

    def _entropy(self, frame: np.ndarray) -> float:
        hist = cv2.calcHist([frame.astype(np.uint8)], [0], None, [256], [0, 256])
        if hist.sum() == 0:
            return 0.0
        hist /= hist.sum()
        hist = hist[hist > 0]
        return float(-np.sum(hist * np.log2(hist)))

    def _temporal_noise(self) -> float:
        if len(self.frame_buffer) < 2:
            return float('inf')
        diffs = [np.std(self.frame_buffer[i+1] - self.frame_buffer[i]) 
                 for i in range(len(self.frame_buffer)-1)]
        return float(np.mean(diffs))

    def analyze(self, frame: np.ndarray) -> dict:
        self.add_frame(frame)
        if len(self.frame_buffer) < 2:
            return {"injection_detected": False, "injection_score": 0.0, "reasons": []}

        entropy = self._entropy(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        noise = self._temporal_noise()
        
        low_noise = noise < self.noise_threshold
        high_entropy = entropy > self.entropy_threshold
        
        injection_score = 0.0
        reasons = []

        if low_noise:
            injection_score += 0.55
            reasons.append(f"Temporal noise too low ({noise:.2f}) - matching virtual camera signatures.")
        if high_entropy:
            injection_score += 0.45
            reasons.append(f"Entropy anomalous ({entropy:.2f}) - matching screen capture signatures.")
        
        return {
            "injection_detected": injection_score > 0.5,
            "injection_score": min(injection_score, 1.0),
            "temporal_noise": noise,
            "frame_entropy": entropy,
            "reasons": reasons
        }
