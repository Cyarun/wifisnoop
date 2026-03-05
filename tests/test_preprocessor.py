"""Tests for CSI preprocessor"""

import numpy as np
from aggregator.preprocessor import CSIPreprocessor


def test_preprocessor_init():
    pp = CSIPreprocessor(sample_rate=100, window_size=200)
    assert pp.sample_rate == 100
    assert pp.window_size == 200


def test_add_frames_returns_none_initially():
    pp = CSIPreprocessor(window_size=50)
    amp = np.random.rand(64).astype(np.float32) * 20
    phase = np.random.rand(64).astype(np.float32) * np.pi

    # First few frames should return None (buffer not full enough)
    for i in range(15):
        result = pp.add_frame(0, amp, phase, float(i))
    assert result is None


def test_add_frames_returns_features():
    pp = CSIPreprocessor(window_size=50)

    for i in range(25):
        amp = np.random.rand(64).astype(np.float32) * 20
        phase = np.random.rand(64).astype(np.float32) * np.pi
        result = pp.add_frame(0, amp, phase, float(i))

    assert result is not None
    assert result.node_id == 0
    assert result.amplitude_mean.shape == (64,)
    assert result.amplitude_var.shape == (64,)
    assert isinstance(result.nbvi, float)
    assert result.pca_components.shape == (3,)


def test_calibrate_baseline():
    pp = CSIPreprocessor(window_size=50)

    # Fill buffer with stable signal
    for i in range(30):
        amp = np.ones(64, dtype=np.float32) * 20
        phase = np.zeros(64, dtype=np.float32)
        pp.add_frame(0, amp, phase, float(i))

    pp.calibrate_baseline(0)
    assert pp.baseline[0] is not None
    np.testing.assert_allclose(pp.baseline[0], 20.0, atol=0.1)


def test_motion_increases_nbvi():
    pp = CSIPreprocessor(window_size=50)

    # Stable signal
    for i in range(30):
        amp = np.ones(64, dtype=np.float32) * 20
        phase = np.zeros(64, dtype=np.float32)
        stable_result = pp.add_frame(0, amp, phase, float(i))

    stable_nbvi = stable_result.nbvi if stable_result else 0

    # Now add motion (high variance)
    for i in range(30, 60):
        amp = np.ones(64, dtype=np.float32) * 20 + np.random.randn(64) * 10
        phase = np.random.randn(64).astype(np.float32) * 0.5
        motion_result = pp.add_frame(0, amp, phase, float(i))

    assert motion_result is not None
    assert motion_result.nbvi > stable_nbvi
