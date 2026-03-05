"""
WRF-GS: Wireless Radiation Field reconstruction via 3D Gaussian Splatting.
Models WiFi signal propagation in 3D space for room geometry estimation.

Based on: 'Neural Representation for Wireless Radiation Field Reconstruction:
A 3D Gaussian Splatting Approach' (INFOCOM 2025)
"""

import torch
import torch.nn as nn
import numpy as np


class WirelessGaussian:
    """Single 3D Gaussian primitive representing a signal interaction point"""

    def __init__(self, position: torch.Tensor, scale: torch.Tensor,
                 rotation: torch.Tensor, opacity: float,
                 signal_response: torch.Tensor):
        self.position = position        # [3]
        self.scale = scale              # [3]
        self.rotation = rotation        # [4] quaternion
        self.opacity = opacity          # scalar
        self.signal_response = signal_response  # [num_subcarriers] complex


class ScenarioRepresentationNetwork(nn.Module):
    """
    Encodes the physical environment as a set of 3D Gaussians.
    Each Gaussian captures how that spatial region interacts with WiFi signals.
    """

    def __init__(self, num_gaussians: int = 512, signal_dim: int = 64):
        super().__init__()

        self.num_gaussians = num_gaussians

        # Learnable Gaussian parameters
        self.positions = nn.Parameter(torch.randn(num_gaussians, 3) * 2.0)
        self.scales = nn.Parameter(torch.ones(num_gaussians, 3) * -2.0)  # log scale
        self.rotations = nn.Parameter(torch.zeros(num_gaussians, 4))
        self.rotations.data[:, 0] = 1.0  # identity quaternion
        self.opacities = nn.Parameter(torch.zeros(num_gaussians))

        # Per-Gaussian signal response network
        self.signal_mlp = nn.Sequential(
            nn.Linear(3 + 3, 128),  # position + direction
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, signal_dim * 2),  # complex: real + imag
        )

    def forward(self):
        return {
            'positions': self.positions,
            'scales': torch.exp(self.scales),
            'rotations': torch.nn.functional.normalize(self.rotations, dim=-1),
            'opacities': torch.sigmoid(self.opacities),
        }


class ElectromagneticSplatter(nn.Module):
    """
    Projects 3D Gaussians into signal space.
    Computes expected CSI at receiver positions given TX position and Gaussians.
    """

    def __init__(self, num_subcarriers: int = 64, frequency_ghz: float = 2.4):
        super().__init__()
        self.num_subcarriers = num_subcarriers
        self.wavelength = 3e8 / (frequency_ghz * 1e9)  # meters

        self.response_net = nn.Sequential(
            nn.Linear(7, 64),  # distance + direction(3) + gaussian_scale(3)
            nn.ReLU(),
            nn.Linear(64, num_subcarriers * 2),  # complex CSI prediction
        )

    def forward(self, gaussians: dict, tx_pos: torch.Tensor,
                rx_pos: torch.Tensor) -> torch.Tensor:
        """
        Render expected CSI at receiver given transmitter and scene Gaussians.

        Args:
            gaussians: dict from ScenarioRepresentationNetwork
            tx_pos: [3] transmitter position
            rx_pos: [batch_rx, 3] receiver positions

        Returns:
            predicted_csi: [batch_rx, num_subcarriers, 2] (real, imag)
        """
        positions = gaussians['positions']    # [G, 3]
        scales = gaussians['scales']          # [G, 3]
        opacities = gaussians['opacities']    # [G]

        batch_rx = rx_pos.shape[0]
        num_g = positions.shape[0]

        # Distance from TX to each Gaussian
        tx_to_g = positions - tx_pos.unsqueeze(0)         # [G, 3]
        dist_tx_g = torch.norm(tx_to_g, dim=-1, keepdim=True)  # [G, 1]

        # Distance from each Gaussian to each RX
        g_to_rx = rx_pos.unsqueeze(1) - positions.unsqueeze(0)  # [Rx, G, 3]
        dist_g_rx = torch.norm(g_to_rx, dim=-1, keepdim=True)   # [Rx, G, 1]

        # Total path length per Gaussian per RX
        total_dist = dist_tx_g.unsqueeze(0) + dist_g_rx  # [Rx, G, 1]

        # Direction features
        direction = g_to_rx / (dist_g_rx + 1e-6)  # [Rx, G, 3]

        # Build input features for response network
        features = torch.cat([
            total_dist,
            direction,
            scales.unsqueeze(0).expand(batch_rx, -1, -1),
        ], dim=-1)  # [Rx, G, 7]

        # Per-Gaussian CSI contribution
        response = self.response_net(features)  # [Rx, G, subcarriers*2]
        response = response.reshape(batch_rx, num_g, self.num_subcarriers, 2)

        # Weight by opacity and distance attenuation
        weight = opacities.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # [1, G, 1, 1]
        attenuation = self.wavelength / (4 * np.pi * total_dist.unsqueeze(-1) + 1e-6)

        # Sum contributions from all Gaussians
        csi = (response * weight * attenuation).sum(dim=1)  # [Rx, subcarriers, 2]

        return csi


class WRFGSModel(nn.Module):
    """
    Complete WRF-GS model for room reconstruction from WiFi CSI.
    """

    def __init__(self, num_gaussians: int = 512,
                 num_subcarriers: int = 64):
        super().__init__()
        self.scene = ScenarioRepresentationNetwork(
            num_gaussians=num_gaussians)
        self.splatter = ElectromagneticSplatter(
            num_subcarriers=num_subcarriers)

    def forward(self, tx_pos: torch.Tensor,
                rx_pos: torch.Tensor) -> torch.Tensor:
        gaussians = self.scene()
        return self.splatter(gaussians, tx_pos, rx_pos)

    def get_room_geometry(self, opacity_threshold: float = 0.5):
        """Extract room boundary points from high-opacity Gaussians"""
        with torch.no_grad():
            gaussians = self.scene()
            mask = gaussians['opacities'] > opacity_threshold
            return gaussians['positions'][mask].cpu().numpy()
