"""Tests for presence detector"""

import numpy as np
from aggregator.preprocessor import CSIFeatures
from models.presence.detector import PresenceDetector, RoomState


def _make_features(node_id=0, nbvi=0.01, spectral_energy=0.0):
    return CSIFeatures(
        timestamp=0.0,
        node_id=node_id,
        amplitude_mean=np.zeros(64),
        amplitude_var=np.ones(64) * nbvi,
        phase_diff=np.zeros(64),
        nbvi=nbvi,
        spectral_energy=spectral_energy,
        pca_components=np.zeros(3),
    )


def test_empty_room():
    detector = PresenceDetector()
    # Low NBVI = empty
    features = {0: _make_features(nbvi=0.001)}
    result = detector.detect(features)
    assert result.state == RoomState.EMPTY


def test_motion_detected():
    detector = PresenceDetector(motion_threshold=0.1)
    # Prime baseline
    for _ in range(10):
        detector.detect({0: _make_features(nbvi=0.001)})

    # High NBVI = motion
    result = detector.detect({0: _make_features(nbvi=5.0)})
    assert result.state == RoomState.MOTION
    assert result.confidence > 0.5


def test_multi_node_fusion():
    detector = PresenceDetector()
    # Prime baselines
    for _ in range(10):
        detector.detect({
            0: _make_features(0, nbvi=0.001),
            1: _make_features(1, nbvi=0.001),
        })

    # Only one node detects motion
    result = detector.detect({
        0: _make_features(0, nbvi=5.0),
        1: _make_features(1, nbvi=0.001),
    })
    # Should still detect (max fusion)
    assert result.state != RoomState.EMPTY


def test_no_features():
    detector = PresenceDetector()
    result = detector.detect({})
    assert result.state == RoomState.EMPTY
    assert result.confidence == 0.5
