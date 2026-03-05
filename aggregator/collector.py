"""
CSI UDP Collector — receives CSI frames from ESP32-S3 nodes
"""

import socket
import struct
import time
import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import UDP_HOST, UDP_PORT

logger = logging.getLogger(__name__)

# Must match csi_common.h csi_packet_header_t
HEADER_FORMAT = '<BQbbBBHB6s6s'
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


@dataclass
class CSIFrame:
    version: int
    timestamp_us: int
    rssi: int
    noise_floor: int
    channel: int
    bandwidth: int  # 0=HT20, 1=HT40
    num_subcarriers: int
    node_id: int
    mac_src: bytes
    mac_dst: bytes
    csi_raw: np.ndarray        # complex64 array [num_subcarriers]
    amplitude: np.ndarray      # float32 array [num_subcarriers]
    phase: np.ndarray          # float32 array [num_subcarriers]
    recv_time: float           # host receive timestamp


def parse_csi_packet(data: bytes) -> CSIFrame | None:
    if len(data) < HEADER_SIZE:
        return None

    header = struct.unpack(HEADER_FORMAT, data[:HEADER_SIZE])
    version, timestamp_us, rssi, noise_floor, channel, bandwidth, \
        num_subcarriers, node_id, mac_src, mac_dst = header

    # CSI data: int8 I,Q pairs after header
    csi_bytes = data[HEADER_SIZE:]
    expected_len = num_subcarriers * 2
    if len(csi_bytes) < expected_len:
        return None

    iq_data = np.frombuffer(csi_bytes[:expected_len], dtype=np.int8)
    i_vals = iq_data[0::2].astype(np.float32)
    q_vals = iq_data[1::2].astype(np.float32)

    csi_complex = i_vals + 1j * q_vals
    amplitude = np.abs(csi_complex)
    phase = np.angle(csi_complex)

    return CSIFrame(
        version=version,
        timestamp_us=timestamp_us,
        rssi=rssi,
        noise_floor=noise_floor,
        channel=channel,
        bandwidth=bandwidth,
        num_subcarriers=num_subcarriers,
        node_id=node_id,
        mac_src=mac_src,
        mac_dst=mac_dst,
        csi_raw=csi_complex,
        amplitude=amplitude,
        phase=phase,
        recv_time=time.time(),
    )


class CSICollector:
    def __init__(self, host: str = UDP_HOST, port: int = UDP_PORT):
        self.host = host
        self.port = port
        self.sock = None
        self.running = False
        self.callbacks: list[Callable[[CSIFrame], None]] = []
        self.frame_count = 0

    def on_frame(self, callback: Callable[[CSIFrame], None]):
        self.callbacks.append(callback)

    def start(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((self.host, self.port))
        self.sock.settimeout(1.0)
        self.running = True

        logger.info('CSI collector listening on %s:%d', self.host, self.port)

        while self.running:
            try:
                data, addr = self.sock.recvfrom(4096)
                frame = parse_csi_packet(data)
                if frame:
                    self.frame_count += 1
                    for cb in self.callbacks:
                        cb(frame)
            except socket.timeout:
                continue
            except Exception as e:
                logger.error('Error receiving CSI: %s', e)

    def stop(self):
        self.running = False
        if self.sock:
            self.sock.close()
        logger.info('Collector stopped. Total frames: %d', self.frame_count)
