"""
CSI Preprocessor — filtering, calibration, feature extraction
"""

import numpy as np
from scipy import signal
from collections import deque
from dataclasses import dataclass

from .config import CSI_SAMPLE_RATE, CSI_WINDOW_SIZE


@dataclass
class CSIFeatures:
    timestamp: float
    node_id: int
    amplitude_mean: np.ndarray      # [num_subcarriers]
    amplitude_var: np.ndarray       # [num_subcarriers]
    phase_diff: np.ndarray          # [num_subcarriers] phase change rate
    nbvi: float                     # Normalized Body Velocity Index
    spectral_energy: float          # Total spectral energy in motion band
    pca_components: np.ndarray      # Top-3 PCA components


class CSIPreprocessor:
    def __init__(self, sample_rate: int = CSI_SAMPLE_RATE,
                 window_size: int = CSI_WINDOW_SIZE):
        self.sample_rate = sample_rate
        self.window_size = window_size
        self.buffers: dict[int, deque] = {}  # node_id -> amplitude buffer
        self.phase_buffers: dict[int, deque] = {}
        self.baseline: dict[int, np.ndarray | None] = {}  # empty room baseline

        # Bandpass filters
        nyq = sample_rate / 2.0
        # Motion band: 1-10 Hz
        self.b_motion, self.a_motion = signal.butter(
            4, [1.0 / nyq, min(10.0 / nyq, 0.99)], btype='band')
        # Breathing band: 0.1-0.5 Hz
        if 0.1 / nyq < 1.0 and 0.5 / nyq < 1.0:
            self.b_breath, self.a_breath = signal.butter(
                4, [0.1 / nyq, 0.5 / nyq], btype='band')
        else:
            self.b_breath = self.a_breath = None

    def _ensure_buffer(self, node_id: int):
        if node_id not in self.buffers:
            self.buffers[node_id] = deque(maxlen=self.window_size)
            self.phase_buffers[node_id] = deque(maxlen=self.window_size)
            self.baseline[node_id] = None

    def calibrate_baseline(self, node_id: int):
        """Set current buffer average as empty-room baseline"""
        self._ensure_buffer(node_id)
        if len(self.buffers[node_id]) > 10:
            self.baseline[node_id] = np.mean(
                list(self.buffers[node_id]), axis=0)

    def add_frame(self, node_id: int, amplitude: np.ndarray,
                  phase: np.ndarray, timestamp: float) -> CSIFeatures | None:
        self._ensure_buffer(node_id)
        self.buffers[node_id].append(amplitude)
        self.phase_buffers[node_id].append(phase)

        if len(self.buffers[node_id]) < 20:
            return None

        amp_window = np.array(list(self.buffers[node_id]))  # [T, subcarriers]
        phase_window = np.array(list(self.phase_buffers[node_id]))

        # Subtract baseline if available
        if self.baseline[node_id] is not None:
            amp_window = amp_window - self.baseline[node_id]

        # Per-subcarrier statistics
        amp_mean = np.mean(amp_window, axis=0)
        amp_var = np.var(amp_window, axis=0)

        # Phase difference (rate of change)
        phase_diff = np.mean(np.abs(np.diff(phase_window, axis=0)), axis=0)

        # NBVI: Normalized Body Velocity Index
        # Mean variance across subcarriers, normalized by baseline
        nbvi = float(np.mean(amp_var))
        if self.baseline[node_id] is not None:
            baseline_power = float(np.mean(self.baseline[node_id] ** 2))
            if baseline_power > 0:
                nbvi = nbvi / baseline_power

        # Spectral energy in motion band (1-10 Hz)
        # filtfilt padlen = 3 * max(len(a), len(b)) = 3*9 = 27 for order-4 butter
        spectral_energy = 0.0
        min_filtfilt_len = 3 * max(len(self.a_motion), len(self.b_motion)) + 1
        if amp_window.shape[0] >= min_filtfilt_len:
            filtered = signal.filtfilt(
                self.b_motion, self.a_motion, amp_window, axis=0)
            spectral_energy = float(np.mean(filtered ** 2))

        # PCA: top 3 components of amplitude window
        centered = amp_window - amp_mean
        if centered.shape[0] > 3:
            try:
                u, s, _ = np.linalg.svd(centered, full_matrices=False)
                pca_components = s[:3]
            except np.linalg.LinAlgError:
                pca_components = np.zeros(3)
        else:
            pca_components = np.zeros(3)

        return CSIFeatures(
            timestamp=timestamp,
            node_id=node_id,
            amplitude_mean=amp_mean,
            amplitude_var=amp_var,
            phase_diff=phase_diff,
            nbvi=nbvi,
            spectral_energy=spectral_energy,
            pca_components=pca_components,
        )
