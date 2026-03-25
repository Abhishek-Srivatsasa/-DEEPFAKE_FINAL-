import numpy as np
import cv2
from scipy import signal as scipy_signal
from scipy.interpolate import interp1d

class RPPGExtractor:
    def __init__(self, window_seconds: int = 10):
        self.window_seconds = window_seconds
        self.timestamps = []
        self.g_values = []
        
        # Stable face tracking limits motion noise
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.last_face = None

    def add_frame(self, frame: np.ndarray, timestamp_ms: float = 0.0) -> None:
        if frame is None or frame.size == 0:
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) > 0:
            # Pick largest bounding box
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            self.last_face = faces[0]
        
        if self.last_face is None:
            return  # No face ever detected

        x, y, w, h = self.last_face

        # Strict Forehead Crop: top 10-30% of face, center 50%
        # avoiding background, hair, and eyes
        fw = int(w * 0.5)
        fh = int(h * 0.2)
        fx = int(x + w * 0.25)
        fy = int(y + h * 0.10)
        
        # Ensure bounds
        fx, fy = max(0, fx), max(0, fy)
        fx2, fy2 = min(frame.shape[1], fx + fw), min(frame.shape[0], fy + fh)
        
        forehead = frame[fy:fy2, fx:fx2]
        if forehead.size == 0:
            return
            
        g_mean = float(np.mean(forehead[:, :, 1]))
        
        self.timestamps.append(timestamp_ms)
        self.g_values.append(g_mean)

        # Truncate buffer to window_seconds
        cutoff_time = timestamp_ms - (self.window_seconds * 1000.0)
        while len(self.timestamps) > 0 and self.timestamps[0] < cutoff_time:
            self.timestamps.pop(0)
            self.g_values.pop(0)

    def compute_bpm(self) -> dict:
        # Require at least 3 seconds of data and 15 frames
        if len(self.timestamps) < 15 or (self.timestamps[-1] - self.timestamps[0]) < 3000:
            return {"bpm": 0.0, "liveness_score": 0.0, "signal": [], "ready": False}
            
        t = np.array(self.timestamps) / 1000.0
        t = t - t[0]  # Normalize time
        y = np.array(self.g_values)
        
        # If FPS is too low/variable, we interpolate to 30Hz for stable processing
        fs_interp = 30.0
        t_interp = np.arange(t[0], t[-1], 1.0 / fs_interp)
        
        if len(t_interp) < 15:
            return {"bpm": 0.0, "liveness_score": 0.0, "signal": [], "ready": False}

        # Spline Interpolation to enforce uniform sampling grid
        interpf = interp1d(t, y, kind='cubic', bounds_error=False, fill_value="extrapolate")
        y_interp = interpf(t_interp)
        
        # Detrend
        y_detrended = scipy_signal.detrend(y_interp)
        y_norm = (y_detrended - np.mean(y_detrended)) / (np.std(y_detrended) + 1e-8)
        
        # Bandpass filter (0.7 Hz to 3.0 Hz = 42 to 180 BPM)
        low_hz = 0.7
        high_hz = 3.0
        nyq = fs_interp / 2.0
        
        b, a = scipy_signal.butter(3, [low_hz/nyq, high_hz/nyq], btype='band')
        try:
            filtered = scipy_signal.filtfilt(b, a, y_norm)
        except Exception:
            filtered = y_norm
            
        # Fast Fourier Transform (FFT)
        fft_data = np.abs(np.fft.rfft(filtered))
        freqs = np.fft.rfftfreq(len(filtered), d=1.0/fs_interp)
        
        valid_mask = (freqs >= 0.7) & (freqs <= 3.0)
        if not np.any(valid_mask):
            return {"bpm": 0.0, "liveness_score": 0.0, "signal": filtered[-30:].tolist(), "ready": True}
            
        valid_freqs = freqs[valid_mask]
        valid_fft = fft_data[valid_mask]
        
        dominant_freq = valid_freqs[np.argmax(valid_fft)]
        bpm = float(dominant_freq * 60.0)
        
        # Signal Quality / Liveness Check via Signal to Noise Ratio
        peak_power = np.max(valid_fft)
        total_power = np.sum(fft_data)
        snr = peak_power / (total_power + 1e-8)
        
        # True algorithmic liveness based purely on spectral Signal-to-Noise Ratio
        # A real heartbeat produces a concentrated power peak (high SNR). 
        # Screen injections or photos produce flat diffuse noise (low SNR).
        liveness_score = float(np.clip(snr * 3.5, 0.0, 1.0))
            
        return {
            "bpm": round(bpm, 1),
            "liveness_score": round(liveness_score, 2),
            "signal": filtered[-30:].tolist(),
            "ready": True
        }
