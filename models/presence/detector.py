"""
Module A: Presence & Motion Detection
Threshold-based + ML-enhanced detection from CSI features
"""

import time
import logging
from enum import Enum
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


class RoomState(Enum):
    EMPTY = 'empty'
    STATIC_PRESENCE = 'static_presence'
    MOTION = 'motion'


@dataclass
class DetectionResult:
    state: RoomState
    confidence: float       # 0.0 - 1.0
    motion_score: float     # 0 - 100
    timestamp: float
    node_scores: dict       # per-node contribution


class PresenceDetector:
    """
    Adaptive threshold-based presence/motion detector.
    Inspired by ESPectre's NBVI + MVS segmentation approach.
    """

    def __init__(self, motion_threshold: float = 0.15,
                 presence_threshold: float = 0.05,
                 decay_rate: float = 0.95):
        self.motion_threshold = motion_threshold
        self.presence_threshold = presence_threshold
        self.decay_rate = decay_rate
        self.adaptive_baseline = {}   # node_id -> running baseline
        self.state_history = []
        self.current_state = RoomState.EMPTY

    def update_threshold(self, node_id: int, nbvi: float):
        """Exponential moving average for adaptive baseline"""
        if node_id not in self.adaptive_baseline:
            self.adaptive_baseline[node_id] = nbvi
        else:
            # Only update baseline when room appears empty
            if nbvi < self.presence_threshold:
                self.adaptive_baseline[node_id] = (
                    self.decay_rate * self.adaptive_baseline[node_id] +
                    (1 - self.decay_rate) * nbvi
                )

    def detect(self, features_by_node: dict) -> DetectionResult:
        """
        Fuse features from multiple nodes into a single detection.

        Args:
            features_by_node: {node_id: CSIFeatures}

        Returns:
            DetectionResult with fused state
        """
        node_scores = {}
        nbvi_values = []

        for node_id, features in features_by_node.items():
            self.update_threshold(node_id, features.nbvi)
            baseline = self.adaptive_baseline.get(node_id, 0.01)
            normalized = features.nbvi / max(baseline, 1e-6)
            node_scores[node_id] = min(normalized * 50, 100.0)
            nbvi_values.append(normalized)

        if not nbvi_values:
            return DetectionResult(
                state=RoomState.EMPTY,
                confidence=0.5,
                motion_score=0.0,
                timestamp=time.time(),
                node_scores={},
            )

        # Fuse: use max across nodes (any node detecting = detection)
        max_nbvi = max(nbvi_values)
        mean_nbvi = np.mean(nbvi_values)
        motion_score = min(mean_nbvi * 50, 100.0)

        if max_nbvi > self.motion_threshold / max(
                min(self.adaptive_baseline.values()), 1e-6):
            state = RoomState.MOTION
            confidence = min(max_nbvi / (self.motion_threshold * 2), 1.0)
        elif max_nbvi > self.presence_threshold / max(
                min(self.adaptive_baseline.values()), 1e-6):
            state = RoomState.STATIC_PRESENCE
            confidence = min(max_nbvi / self.motion_threshold, 1.0)
        else:
            state = RoomState.EMPTY
            confidence = 1.0 - min(max_nbvi / self.presence_threshold, 1.0)

        result = DetectionResult(
            state=state,
            confidence=float(confidence),
            motion_score=float(motion_score),
            timestamp=time.time(),
            node_scores=node_scores,
        )

        self.current_state = state
        self.state_history.append(result)
        if len(self.state_history) > 1000:
            self.state_history = self.state_history[-500:]

        return result
