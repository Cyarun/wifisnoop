"""
CSI2PC: CSI to 3D Point Cloud via Transformer
Adapted from 'Spatio-Temporal 3D Point Clouds from WiFi-CSI Data via Transformer Networks'
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Learned positional encoding for antenna-subcarrier positions"""

    def __init__(self, d_model: int, max_antennas: int = 6,
                 max_subcarriers: int = 128):
        super().__init__()
        self.antenna_embed = nn.Embedding(max_antennas, d_model)
        self.subcarrier_embed = nn.Embedding(max_subcarriers, d_model)

    def forward(self, antenna_ids: torch.Tensor,
                subcarrier_ids: torch.Tensor) -> torch.Tensor:
        return self.antenna_embed(antenna_ids) + self.subcarrier_embed(subcarrier_ids)


class TemporalEncoder(nn.Module):
    """1D convolution to extract temporal patterns from CSI slices"""

    def __init__(self, in_channels: int = 2, out_channels: int = 64,
                 num_slices: int = 10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, channels=2(amp+phase), time_slices]
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)  # [batch, out_channels]
        return x


class CSI2PCTransformer(nn.Module):
    """
    Full CSI-to-3D-PointCloud model.

    Input: CSI tensor [batch, num_nodes, num_subcarriers, 2(amp+phase), time_slices]
    Output: Point cloud [batch, num_points, 3(x,y,z)]
    """

    def __init__(self, num_nodes: int = 4, num_subcarriers: int = 64,
                 time_slices: int = 10, d_model: int = 128,
                 nhead: int = 4, num_encoder_layers: int = 4,
                 num_decoder_layers: int = 4, num_output_points: int = 1200):
        super().__init__()

        self.num_nodes = num_nodes
        self.num_subcarriers = num_subcarriers
        self.num_tokens = num_nodes * num_subcarriers

        # Temporal feature extraction per antenna-subcarrier pair
        self.temporal_encoder = TemporalEncoder(
            in_channels=2, out_channels=d_model, num_slices=time_slices)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(
            d_model, max_antennas=num_nodes, max_subcarriers=num_subcarriers)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers)

        # Transformer decoder (cross-attention to output points)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers)

        # Learnable query tokens for output points
        self.point_queries = nn.Parameter(
            torch.randn(1, num_output_points, d_model) * 0.02)

        # Output projection to 3D coordinates
        self.output_proj = nn.Linear(d_model, 3)

    def forward(self, csi: torch.Tensor) -> torch.Tensor:
        """
        Args:
            csi: [batch, num_nodes, num_subcarriers, 2, time_slices]
        Returns:
            points: [batch, num_output_points, 3]
        """
        batch_size = csi.shape[0]

        # Flatten nodes × subcarriers into token sequence
        # [batch, nodes * subcarriers, 2, time]
        x = csi.reshape(batch_size, self.num_tokens, 2, -1)

        # Temporal encoding per token
        # [batch * tokens, 2, time] -> [batch * tokens, d_model]
        x = x.reshape(batch_size * self.num_tokens, 2, -1)
        x = self.temporal_encoder(x)
        x = x.reshape(batch_size, self.num_tokens, -1)

        # Add positional encoding
        antenna_ids = torch.arange(self.num_nodes, device=csi.device)
        antenna_ids = antenna_ids.repeat_interleave(self.num_subcarriers)
        subcarrier_ids = torch.arange(self.num_subcarriers, device=csi.device)
        subcarrier_ids = subcarrier_ids.repeat(self.num_nodes)

        pos = self.pos_encoding(antenna_ids, subcarrier_ids)
        x = x + pos.unsqueeze(0)

        # Transformer encoder
        memory = self.transformer_encoder(x)

        # Transformer decoder with learnable point queries
        queries = self.point_queries.expand(batch_size, -1, -1)
        decoded = self.transformer_decoder(queries, memory)

        # Project to 3D coordinates
        points = self.output_proj(decoded)

        return points


def chamfer_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Chamfer distance loss between predicted and ground truth point clouds.

    Args:
        pred: [batch, N, 3]
        target: [batch, M, 3]
    Returns:
        scalar loss
    """
    # pred -> target
    diff_p2t = pred.unsqueeze(2) - target.unsqueeze(1)  # [B, N, M, 3]
    dist_p2t = torch.sum(diff_p2t ** 2, dim=-1)          # [B, N, M]
    min_p2t = torch.min(dist_p2t, dim=2).values           # [B, N]

    # target -> pred
    min_t2p = torch.min(dist_p2t, dim=1).values           # [B, M]

    return torch.mean(min_p2t) + torch.mean(min_t2p)
