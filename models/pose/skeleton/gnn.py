"""
Skeleton Graph Neural Network — enforces skeletal constraints on predicted keypoints.
Uses message passing over the body graph to refine joint positions.
"""

import torch
import torch.nn as nn

from ..gaussian_pose import SKELETON_EDGES


class SkeletonGNN(nn.Module):
    """
    Graph Neural Network for skeleton refinement.
    Operates on the 17-joint COCO skeleton graph.
    """

    def __init__(self, joint_dim: int = 3, hidden_dim: int = 64,
                 num_layers: int = 3, num_joints: int = 17):
        super().__init__()

        self.num_joints = num_joints
        self.edges = SKELETON_EDGES

        # Build adjacency
        self.register_buffer('adj', self._build_adjacency())

        # Node encoder
        self.node_encoder = nn.Linear(joint_dim, hidden_dim)

        # Message passing layers
        self.mp_layers = nn.ModuleList([
            MessagePassingLayer(hidden_dim) for _ in range(num_layers)
        ])

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, joint_dim)

    def _build_adjacency(self) -> torch.Tensor:
        adj = torch.zeros(self.num_joints, self.num_joints)
        for i, j in self.edges:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
        # Self-connections
        adj += torch.eye(self.num_joints)
        # Normalize
        degree = adj.sum(dim=1, keepdim=True)
        adj = adj / degree
        return adj

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        """
        Refine keypoints using graph message passing.

        Args:
            keypoints: [batch, 17, 3] raw predicted keypoints
        Returns:
            refined: [batch, 17, 3] refined keypoints
        """
        h = self.node_encoder(keypoints)  # [B, 17, hidden]

        for mp in self.mp_layers:
            h = mp(h, self.adj)

        delta = self.output_proj(h)  # [B, 17, 3]
        return keypoints + delta


class MessagePassingLayer(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.message_fn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
        self.update_fn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: [batch, num_nodes, hidden]
            adj: [num_nodes, num_nodes] normalized adjacency
        """
        # Aggregate neighbor features
        agg = torch.matmul(adj, h)  # [B, N, hidden]

        # Message
        msg = self.message_fn(torch.cat([h, agg], dim=-1))

        # Update
        h_new = self.update_fn(torch.cat([h, msg], dim=-1))
        return self.norm(h_new + h)  # residual
