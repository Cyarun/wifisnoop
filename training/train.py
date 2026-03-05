"""
WifiSnoop Training Entry Point
Trains the CSI → 3D Point Cloud → Pose pipeline
"""

import argparse
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from models.pose.csi2pc import CSI2PCTransformer, chamfer_loss
from models.pose.gaussian_pose import GaussianBodyModel, keypoint_loss
from models.pose.skeleton.gnn import SkeletonGNN
from training.datasets.csi_dataset import create_dataloader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WifiSnoopPipeline(nn.Module):
    """End-to-end: CSI → Point Cloud → Gaussian Body → Skeleton"""

    def __init__(self, num_nodes: int = 4, num_subcarriers: int = 64,
                 time_slices: int = 10):
        super().__init__()
        self.csi2pc = CSI2PCTransformer(
            num_nodes=num_nodes,
            num_subcarriers=num_subcarriers,
            time_slices=time_slices,
            num_output_points=1200,
        )
        self.gaussian_body = GaussianBodyModel(num_points=1200)
        self.skeleton_gnn = SkeletonGNN()

    def forward(self, csi: torch.Tensor):
        point_cloud = self.csi2pc(csi)
        body_output = self.gaussian_body(point_cloud)
        refined_keypoints = self.skeleton_gnn(body_output['keypoints'])
        return {
            'point_cloud': point_cloud,
            'keypoints_raw': body_output['keypoints'],
            'keypoints': refined_keypoints,
            'posture_logits': body_output['posture_logits'],
            'gaussian_means': body_output['gaussian_means'],
            'gaussian_scales': body_output['gaussian_scales'],
        }


def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    num_batches = 0

    for batch in dataloader:
        csi = batch['csi'].to(device)
        gt_keypoints = batch['keypoints'].to(device)

        optimizer.zero_grad()
        output = model(csi)

        # Combined loss
        kp_loss = keypoint_loss(output['keypoints'], gt_keypoints)
        loss = kp_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def validate(model, dataloader, device):
    model.eval()
    total_mpjpe = 0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            csi = batch['csi'].to(device)
            gt_keypoints = batch['keypoints'].to(device)

            output = model(csi)
            mpjpe = torch.mean(torch.norm(
                output['keypoints'] - gt_keypoints, dim=-1))

            total_mpjpe += mpjpe.item()
            num_batches += 1

    return total_mpjpe / max(num_batches, 1)


def main():
    parser = argparse.ArgumentParser(description='WifiSnoop Training')
    parser.add_argument('--data-dir', type=str, required=True)
    parser.add_argument('--output-dir', type=str, default='checkpoints')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num-nodes', type=int, default=4)
    parser.add_argument('--num-subcarriers', type=int, default=64)
    parser.add_argument('--window-size', type=int, default=10)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    logger.info('Device: %s', device)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Data
    dataloader = create_dataloader(
        args.data_dir, batch_size=args.batch_size,
        window_size=args.window_size)
    logger.info('Dataset: %d samples', len(dataloader.dataset))

    # Model
    model = WifiSnoopPipeline(
        num_nodes=args.num_nodes,
        num_subcarriers=args.num_subcarriers,
        time_slices=args.window_size,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    logger.info('Model parameters: %d (%.2f MB)',
                param_count, param_count * 4 / 1024 / 1024)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    best_mpjpe = float('inf')

    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss = train_epoch(model, dataloader, optimizer, device)
        val_mpjpe = validate(model, dataloader, device)  # TODO: separate val set
        scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            'Epoch %d/%d — loss: %.4f — MPJPE: %.4f m — lr: %.2e — %.1fs',
            epoch + 1, args.epochs, train_loss, val_mpjpe,
            optimizer.param_groups[0]['lr'], elapsed)

        if val_mpjpe < best_mpjpe:
            best_mpjpe = val_mpjpe
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'mpjpe': val_mpjpe,
            }, f'{args.output_dir}/best_model.pth')
            logger.info('New best MPJPE: %.4f m — saved checkpoint', val_mpjpe)

    logger.info('Training complete. Best MPJPE: %.4f m', best_mpjpe)


if __name__ == '__main__':
    main()
