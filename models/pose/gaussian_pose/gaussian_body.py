"""
3D Gaussian Body Model — represents human body as a set of 3D Gaussians
for posture estimation from WiFi CSI point clouds.
"""

import torch
import torch.nn as nn
import numpy as np


# COCO 17 keypoint definitions
COCO_KEYPOINTS = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

# Skeleton connectivity (parent-child pairs)
SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),           # head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # arms
    (5, 11), (6, 12), (11, 12),                 # torso
    (11, 13), (13, 15), (12, 14), (14, 16),    # legs
]


class GaussianPrimitive:
    """Single 3D Gaussian representing a body part"""

    def __init__(self, mean: torch.Tensor, covariance: torch.Tensor,
                 opacity: float = 1.0):
        self.mean = mean             # [3] position
        self.covariance = covariance # [3, 3] shape
        self.opacity = opacity


class GaussianBodyModel(nn.Module):
    """
    Maps a 3D point cloud to a Gaussian body representation.

    Input: Point cloud from CSI2PC [batch, N_points, 3]
    Output: 17 COCO keypoints [batch, 17, 3] + Gaussian params
    """

    def __init__(self, num_points: int = 1200, num_keypoints: int = 17,
                 num_gaussians_per_part: int = 8, hidden_dim: int = 256):
        super().__init__()

        self.num_keypoints = num_keypoints
        self.num_gaussians = num_keypoints * num_gaussians_per_part

        # Point cloud encoder (PointNet-style)
        self.point_encoder = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, hidden_dim),
            nn.ReLU(),
        )

        # Global feature (max pool)
        self.global_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Keypoint regression head
        self.keypoint_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_keypoints * 3),
        )

        # Gaussian parameter head (mean offset + scale + rotation per Gaussian)
        self.gaussian_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_gaussians * 7),  # 3 mean + 3 scale + 1 opacity
        )

        # Posture classifier
        self.posture_head = nn.Sequential(
            nn.Linear(hidden_dim + num_keypoints * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 5),  # standing, sitting, lying, bending, unknown
        )

    def forward(self, points: torch.Tensor):
        """
        Args:
            points: [batch, N, 3] point cloud
        Returns:
            dict with keypoints, gaussians, posture_logits
        """
        batch_size = points.shape[0]

        # Encode each point
        point_features = self.point_encoder(points)  # [B, N, hidden]

        # Global feature via max pooling
        global_feat = torch.max(point_features, dim=1).values  # [B, hidden]
        global_feat = self.global_mlp(global_feat)

        # Keypoints
        keypoints = self.keypoint_head(global_feat)
        keypoints = keypoints.reshape(batch_size, self.num_keypoints, 3)

        # Gaussian parameters
        gaussian_params = self.gaussian_head(global_feat)
        gaussian_params = gaussian_params.reshape(
            batch_size, self.num_gaussians, 7)

        gaussian_means = gaussian_params[:, :, :3]
        gaussian_scales = torch.exp(gaussian_params[:, :, 3:6])
        gaussian_opacities = torch.sigmoid(gaussian_params[:, :, 6])

        # Posture classification
        posture_input = torch.cat([
            global_feat, keypoints.reshape(batch_size, -1)], dim=1)
        posture_logits = self.posture_head(posture_input)

        return {
            'keypoints': keypoints,                # [B, 17, 3]
            'gaussian_means': gaussian_means,      # [B, num_gaussians, 3]
            'gaussian_scales': gaussian_scales,     # [B, num_gaussians, 3]
            'gaussian_opacities': gaussian_opacities,  # [B, num_gaussians]
            'posture_logits': posture_logits,      # [B, 5]
            'global_features': global_feat,        # [B, hidden]
        }


def keypoint_loss(pred_kp: torch.Tensor, gt_kp: torch.Tensor,
                  visibility: torch.Tensor | None = None) -> torch.Tensor:
    """
    MPJPE (Mean Per Joint Position Error) loss.

    Args:
        pred_kp: [batch, 17, 3]
        gt_kp: [batch, 17, 3]
        visibility: [batch, 17] optional visibility mask
    """
    diff = torch.norm(pred_kp - gt_kp, dim=-1)  # [batch, 17]
    if visibility is not None:
        diff = diff * visibility
        return diff.sum() / (visibility.sum() + 1e-6)
    return diff.mean()
