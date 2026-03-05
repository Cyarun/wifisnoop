"""
AR Room Stitcher — combines WiFi-based room geometry with visual SLAM data
for multi-room 3D model stitching and AR overlay.
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class RoomModel:
    room_id: str
    points: np.ndarray              # [N, 3] room boundary points
    node_positions: dict            # {node_id: (x, y, z)}
    transform: np.ndarray = field(  # 4x4 transform to global coords
        default_factory=lambda: np.eye(4))
    visual_points: np.ndarray | None = None  # from camera SLAM
    human_poses: list = field(default_factory=list)


class ARStitcher:
    """Stitches multiple room models into a building-scale 3D map"""

    def __init__(self):
        self.rooms: dict[str, RoomModel] = {}

    def add_room(self, room: RoomModel):
        self.rooms[room.room_id] = room

    def register_rooms(self, room_a_id: str, room_b_id: str,
                       shared_node_ids: list[int]):
        """
        Register two rooms using shared ESP32 nodes as anchor points.

        Shared nodes visible from both rooms provide the spatial link
        for coordinate system alignment.
        """
        room_a = self.rooms[room_a_id]
        room_b = self.rooms[room_b_id]

        # Find shared node positions in both coordinate systems
        pts_a = []
        pts_b = []
        for nid in shared_node_ids:
            if nid in room_a.node_positions and nid in room_b.node_positions:
                pts_a.append(room_a.node_positions[nid])
                pts_b.append(room_b.node_positions[nid])

        if len(pts_a) < 3:
            raise ValueError(
                f'Need >= 3 shared nodes, got {len(pts_a)}')

        pts_a = np.array(pts_a)
        pts_b = np.array(pts_b)

        # Compute rigid transform (Procrustes)
        transform = self._procrustes(pts_b, pts_a)
        room_b.transform = room_a.transform @ transform

    def _procrustes(self, source: np.ndarray,
                    target: np.ndarray) -> np.ndarray:
        """Compute rigid 4x4 transform from source to target points"""
        centroid_s = np.mean(source, axis=0)
        centroid_t = np.mean(target, axis=0)

        s_centered = source - centroid_s
        t_centered = target - centroid_t

        H = s_centered.T @ t_centered
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = centroid_t - R @ centroid_s

        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = t
        return transform

    def get_global_model(self) -> dict:
        """Get all rooms in global coordinate system"""
        global_points = []
        global_humans = []

        for room in self.rooms.values():
            T = room.transform
            # Transform room points to global
            pts = room.points
            pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])
            pts_global = (T @ pts_h.T).T[:, :3]
            global_points.append(pts_global)

            # Transform human poses
            for pose in room.human_poses:
                pose_h = np.hstack([pose, np.ones((pose.shape[0], 1))])
                pose_global = (T @ pose_h.T).T[:, :3]
                global_humans.append(pose_global)

        return {
            'room_points': np.vstack(global_points) if global_points else np.empty((0, 3)),
            'human_poses': global_humans,
            'num_rooms': len(self.rooms),
        }

    def export_for_threejs(self) -> dict:
        """Export global model as JSON-serializable dict for Three.js"""
        model = self.get_global_model()
        return {
            'room_points': model['room_points'].tolist(),
            'human_poses': [p.tolist() for p in model['human_poses']],
            'rooms': {
                rid: {
                    'transform': room.transform.tolist(),
                    'node_positions': {
                        str(k): list(v) for k, v in room.node_positions.items()
                    },
                }
                for rid, room in self.rooms.items()
            },
        }
