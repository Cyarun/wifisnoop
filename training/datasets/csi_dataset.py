"""
Chunked CSI Dataset — handles large training data with lazy loading.
Designed for efficient GPU training with PyTorch DataLoader.
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


class CSIDataset(Dataset):
    """
    Lazily loads chunked .npz files for memory-efficient training.
    Supports windowed CSI input (multiple time steps per sample).
    """

    def __init__(self, data_dir: str, window_size: int = 10,
                 node_ids: list[int] | None = None,
                 transform=None):
        self.data_dir = Path(data_dir)
        self.window_size = window_size
        self.transform = transform

        # Load manifest
        manifest_path = self.data_dir / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            self.total_samples = manifest['total_samples']
            self.num_chunks = manifest['num_chunks']
            self.chunk_size = manifest['chunk_size']
        else:
            # Auto-discover chunks
            chunks = sorted(self.data_dir.glob('chunk_*.npz'))
            self.num_chunks = len(chunks)
            self.chunk_size = 1000  # default
            self.total_samples = self.num_chunks * self.chunk_size

        # Discover node IDs from first chunk
        if node_ids is None:
            first_chunk = np.load(
                self.data_dir / 'chunk_000000.npz', allow_pickle=True)
            self.node_ids = sorted(
                int(k.split('_')[-1])
                for k in first_chunk.files if k.startswith('amp_node_'))
        else:
            self.node_ids = node_ids

        # Adjust total for windowing
        self.effective_length = max(0, self.total_samples - self.window_size)

        # Chunk cache (keep 2 chunks in memory)
        self._cache = {}
        self._cache_order = []
        self._max_cache = 2

        logger.info('CSIDataset: %d samples, %d chunks, %d nodes, window=%d',
                     self.total_samples, self.num_chunks,
                     len(self.node_ids), self.window_size)

    def _load_chunk(self, chunk_idx: int) -> dict:
        if chunk_idx in self._cache:
            return self._cache[chunk_idx]

        chunk_file = self.data_dir / f'chunk_{chunk_idx:06d}.npz'
        data = dict(np.load(chunk_file, allow_pickle=True))

        # Evict oldest if cache full
        if len(self._cache) >= self._max_cache:
            oldest = self._cache_order.pop(0)
            del self._cache[oldest]

        self._cache[chunk_idx] = data
        self._cache_order.append(chunk_idx)
        return data

    def __len__(self):
        return self.effective_length

    def __getitem__(self, idx):
        # Map idx to chunk + offset
        chunk_idx = idx // self.chunk_size
        offset = idx % self.chunk_size

        # Collect window of frames
        csi_window = []
        keypoints = None

        for t in range(self.window_size):
            sample_idx = idx + t
            c_idx = sample_idx // self.chunk_size
            c_off = sample_idx % self.chunk_size
            chunk = self._load_chunk(c_idx)

            # Stack amplitude + phase from all nodes
            node_data = []
            for nid in self.node_ids:
                amp_key = f'amp_node_{nid}'
                phase_key = f'phase_node_{nid}'
                if amp_key in chunk and c_off < len(chunk[amp_key]):
                    amp = chunk[amp_key][c_off]
                    phase = chunk[phase_key][c_off]
                    node_data.append(np.stack([amp, phase], axis=0))
                else:
                    # Padding for missing node
                    sub_len = 64
                    node_data.append(np.zeros((2, sub_len), dtype=np.float32))

            csi_window.append(np.stack(node_data, axis=0))

            # Use last frame's keypoints as target
            if t == self.window_size - 1:
                keypoints = chunk['keypoints'][c_off]

        # csi_window: [time, nodes, 2, subcarriers]
        csi_tensor = torch.tensor(
            np.stack(csi_window), dtype=torch.float32)

        # Reshape to model input: [nodes, subcarriers, 2, time]
        csi_tensor = csi_tensor.permute(1, 3, 2, 0)

        keypoints_tensor = torch.tensor(keypoints, dtype=torch.float32)

        sample = {'csi': csi_tensor, 'keypoints': keypoints_tensor}

        if self.transform:
            sample = self.transform(sample)

        return sample


def create_dataloader(data_dir: str, batch_size: int = 32,
                      window_size: int = 10, shuffle: bool = True,
                      num_workers: int = 4) -> DataLoader:
    dataset = CSIDataset(data_dir, window_size=window_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
