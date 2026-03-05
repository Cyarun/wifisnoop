"""Tests for ML model forward passes"""

import torch

from models.pose.csi2pc import CSI2PCTransformer, chamfer_loss
from models.pose.gaussian_pose import GaussianBodyModel, keypoint_loss
from models.pose.skeleton.gnn import SkeletonGNN


def test_csi2pc_forward():
    model = CSI2PCTransformer(
        num_nodes=4, num_subcarriers=64, time_slices=10,
        d_model=64, nhead=4, num_encoder_layers=2,
        num_decoder_layers=2, num_output_points=100)

    csi = torch.randn(2, 4, 64, 2, 10)
    points = model(csi)

    assert points.shape == (2, 100, 3)


def test_gaussian_body_forward():
    model = GaussianBodyModel(num_points=100, hidden_dim=64)
    points = torch.randn(2, 100, 3)

    output = model(points)

    assert output['keypoints'].shape == (2, 17, 3)
    assert output['posture_logits'].shape == (2, 5)
    assert output['gaussian_means'].shape[0] == 2
    assert output['gaussian_means'].shape[2] == 3


def test_skeleton_gnn_forward():
    model = SkeletonGNN(hidden_dim=32, num_layers=2)
    keypoints = torch.randn(2, 17, 3)

    refined = model(keypoints)

    assert refined.shape == (2, 17, 3)
    # Should be close to input (small refinement)
    diff = torch.norm(refined - keypoints, dim=-1).mean()
    assert diff < 10.0  # Sanity check


def test_chamfer_loss():
    pred = torch.randn(2, 50, 3)
    target = torch.randn(2, 60, 3)

    loss = chamfer_loss(pred, target)
    assert loss.shape == ()
    assert loss.item() > 0


def test_keypoint_loss():
    pred = torch.randn(2, 17, 3)
    gt = torch.randn(2, 17, 3)

    loss = keypoint_loss(pred, gt)
    assert loss.shape == ()
    assert loss.item() > 0

    # With visibility mask
    vis = torch.ones(2, 17)
    vis[:, 0] = 0  # Nose not visible
    loss_masked = keypoint_loss(pred, gt, vis)
    assert loss_masked.item() > 0
