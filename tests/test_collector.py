"""Tests for CSI collector and packet parsing"""

import struct
import numpy as np

from aggregator.collector import parse_csi_packet, HEADER_FORMAT, HEADER_SIZE


def _make_packet(node_id=0, num_subcarriers=64, rssi=-50):
    """Create a test CSI packet"""
    header = struct.pack(
        HEADER_FORMAT,
        1, 1000000, rssi, -90, 6, 0, num_subcarriers, node_id,
        b'\xAA' * 6, b'\xBB' * 6,
    )
    # Random I/Q data
    csi_data = np.random.randint(-127, 127, num_subcarriers * 2, dtype=np.int8)
    return header + csi_data.tobytes()


def test_parse_valid_packet():
    packet = _make_packet(node_id=1, num_subcarriers=64, rssi=-45)
    frame = parse_csi_packet(packet)

    assert frame is not None
    assert frame.node_id == 1
    assert frame.rssi == -45
    assert frame.num_subcarriers == 64
    assert frame.amplitude.shape == (64,)
    assert frame.phase.shape == (64,)
    assert frame.csi_raw.shape == (64,)


def test_parse_ht40_packet():
    packet = _make_packet(num_subcarriers=128)
    frame = parse_csi_packet(packet)

    assert frame is not None
    assert frame.num_subcarriers == 128
    assert frame.amplitude.shape == (128,)


def test_parse_short_packet():
    assert parse_csi_packet(b'\x00' * 5) is None


def test_parse_truncated_csi():
    header = struct.pack(
        HEADER_FORMAT,
        1, 1000000, -50, -90, 6, 0, 64, 0,
        b'\x00' * 6, b'\x00' * 6,
    )
    # Only 10 bytes of CSI data instead of 128
    assert parse_csi_packet(header + b'\x00' * 10) is None


def test_amplitude_phase_consistency():
    packet = _make_packet()
    frame = parse_csi_packet(packet)

    # Amplitude should be non-negative
    assert np.all(frame.amplitude >= 0)

    # Phase should be in [-pi, pi]
    assert np.all(frame.phase >= -np.pi)
    assert np.all(frame.phase <= np.pi)

    # Verify complex reconstruction
    reconstructed = frame.amplitude * np.exp(1j * frame.phase)
    np.testing.assert_allclose(
        np.abs(frame.csi_raw), frame.amplitude, atol=1e-5)
