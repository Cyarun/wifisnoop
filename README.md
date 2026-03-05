# WifiSnoop

WiFi CSI-based human detection, 3D Gaussian pose estimation, and AR room reconstruction.

## Overview

WifiSnoop uses WiFi Channel State Information (CSI) from ESP32-S3 mesh networks to detect humans through walls, estimate their 3D body pose using Gaussian modeling, and reconstruct room environments for AR visualization — all without cameras.

**Research project for Cyber Alliance, JNTU University.**

## How It Works

1. **ESP32-S3 sensor mesh** (3-6 nodes) captures WiFi CSI at 100Hz
2. **CSI aggregator** preprocesses and stores signal data
3. **Pose estimation model** converts CSI → 3D point cloud → Gaussian body model → 17-joint skeleton
4. **AR room reconstruction** uses 3D Gaussian Splatting of WiFi radiation fields + visual SLAM
5. **Dashboard** renders real-time 3D visualization with through-wall pose overlay

## Key Capabilities (Planned)

- Through-wall human detection and tracking
- 3D body pose estimation from WiFi signals (17 COCO keypoints)
- 3D Gaussian modeling of human body shape and posture
- WiFi-based room geometry reconstruction (WRF-GS approach)
- AR stitching: multi-room 3D models with human overlays
- Real-time web dashboard with Three.js 3D rendering

## Hardware

- 6x ESP32-S3 DevKitC (N16R8) — ~$8 each
- 6x External 2.4GHz IPEX antennas
- 1x Raspberry Pi 5 (8GB) or Linux workstation
- Total: ~$179

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Firmware | ESP-IDF 5.x + esp-csi |
| Transport | UDP + MQTT |
| Processing | Python 3.11+, NumPy, SciPy |
| ML | PyTorch 2.x (Transformer + GNN) |
| 3D Gaussian Splatting | gsplat / diff-gaussian-rasterization |
| API | FastAPI |
| Dashboard | React + Three.js + WebXR |
| Database | SQLite + Redis |

## Documentation

- [Due Diligence Report](docs/due-diligence.md) — Technology research and market analysis
- [Architecture Plan](docs/architecture-plan.md) — System design, ML pipeline, and research roadmap
- [Phone-Based Approach](docs/phone-based-approach.md) — Alternative ADB-based approach

## Status

Research & planning phase. ESP32-S3 hardware on order.

## License

MIT
