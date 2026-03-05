"""
Synchronized CSI + Camera capture for training data collection.
Aligns WiFi CSI frames with camera-based pose ground truth.
"""

import time
import json
import logging
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LabeledSample:
    timestamp: float
    csi_amplitudes: dict        # {node_id: [subcarriers]}
    csi_phases: dict            # {node_id: [subcarriers]}
    keypoints_3d: list | None   # [[x,y,z], ...] 17 joints, from camera
    posture_label: str | None   # standing, sitting, lying, etc.
    num_persons: int
    room_id: str
    activity_label: str | None


class DataCollector:
    """
    Collects synchronized CSI + ground truth data for model training.
    Saves in chunked format for large dataset handling.
    """

    def __init__(self, output_dir: str, room_id: str,
                 chunk_size: int = 1000):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.room_id = room_id
        self.chunk_size = chunk_size
        self.buffer: list[LabeledSample] = []
        self.chunk_index = 0
        self.total_samples = 0

    def add_sample(self, sample: LabeledSample):
        self.buffer.append(sample)
        self.total_samples += 1

        if len(self.buffer) >= self.chunk_size:
            self._flush_chunk()

    def _flush_chunk(self):
        if not self.buffer:
            return

        chunk_file = self.output_dir / f'chunk_{self.chunk_index:06d}.npz'

        # Convert to numpy arrays for efficient storage
        timestamps = np.array([s.timestamp for s in self.buffer])
        postures = [s.posture_label or 'unknown' for s in self.buffer]
        activities = [s.activity_label or 'unknown' for s in self.buffer]
        num_persons = np.array([s.num_persons for s in self.buffer])

        # CSI data: pad to max subcarriers across nodes
        node_ids = sorted(set(
            nid for s in self.buffer for nid in s.csi_amplitudes.keys()))

        csi_amp = {}
        csi_phase = {}
        for nid in node_ids:
            amp_list = [s.csi_amplitudes.get(nid, []) for s in self.buffer]
            phase_list = [s.csi_phases.get(nid, []) for s in self.buffer]
            max_len = max(len(a) for a in amp_list) if amp_list else 0
            if max_len > 0:
                csi_amp[f'amp_node_{nid}'] = np.array([
                    np.pad(a, (0, max_len - len(a))) for a in amp_list
                ], dtype=np.float32)
                csi_phase[f'phase_node_{nid}'] = np.array([
                    np.pad(p, (0, max_len - len(p))) for p in phase_list
                ], dtype=np.float32)

        # Keypoints
        kp_list = []
        for s in self.buffer:
            if s.keypoints_3d:
                kp_list.append(np.array(s.keypoints_3d, dtype=np.float32))
            else:
                kp_list.append(np.zeros((17, 3), dtype=np.float32))
        keypoints = np.stack(kp_list)

        np.savez_compressed(
            chunk_file,
            timestamps=timestamps,
            keypoints=keypoints,
            num_persons=num_persons,
            postures=np.array(postures),
            activities=np.array(activities),
            room_id=self.room_id,
            **csi_amp,
            **csi_phase,
        )

        logger.info('Saved chunk %d (%d samples) -> %s',
                     self.chunk_index, len(self.buffer), chunk_file)
        self.chunk_index += 1
        self.buffer.clear()

    def finalize(self):
        self._flush_chunk()

        # Write manifest
        manifest = {
            'room_id': self.room_id,
            'total_samples': self.total_samples,
            'num_chunks': self.chunk_index,
            'chunk_size': self.chunk_size,
        }
        manifest_file = self.output_dir / 'manifest.json'
        manifest_file.write_text(json.dumps(manifest, indent=2))
        logger.info('Dataset finalized: %d samples in %d chunks',
                     self.total_samples, self.chunk_index)
