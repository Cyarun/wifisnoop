# WifiSnoop - System Architecture & Research Plan

> ESP32-S3 CSI-based Human Detection, 3D Gaussian Pose Modeling & AR Room Reconstruction
> For: Cyber Alliance, JNTU University Research Project
> Date: 2026-03-06

---

## 1. Research Objectives

### Primary Goals

1. **Through-wall human detection and pose estimation** using WiFi CSI from ESP32-S3 nodes
2. **3D Gaussian modeling** of detected persons for posture estimation
3. **AR-stitched 3D room reconstruction** from WiFi signal data combined with visual SLAM

### Academic Contributions

| Contribution | Novelty |
|-------------|---------|
| ESP32-S3 mesh CSI capture at scale | Low-cost ($8/node) vs. research NICs ($50-100) |
| 3D Gaussian Splatting for WiFi radiation field | Builds on WRF-GS (INFOCOM 2025) |
| CSI-to-3D-pointcloud + pose fusion | Combines CSI2PC (Transformer) + DensePose approaches |
| AR room stitching from WiFi spatial data | Novel: fusing WiFi spatial awareness with AR overlays |

---

## 2. Foundational Research Papers

These papers form the theoretical backbone of WifiSnoop:

| Paper | Venue | Key Contribution | Relevance |
|-------|-------|-------------------|-----------|
| [DensePose From WiFi](https://arxiv.org/abs/2301.00250) | CMU 2023 | WiFi CSI → 24-region UV body coordinates | Core pose estimation method |
| [Person-in-WiFi 3D](https://openaccess.thecvf.com/content/CVPR2024/papers/Yan_Person-in-WiFi_3D_End-to-End_Multi-Person_3D_Pose_Estimation_with_Wi-Fi_CVPR_2024_paper.pdf) | CVPR 2024 | End-to-end multi-person 3D pose from WiFi | Multi-person tracking |
| [CSI2PC: Spatio-Temporal 3D Point Clouds from WiFi-CSI](https://arxiv.org/html/2410.16303v1) | 2024 | Transformer: CSI → 3D point clouds | Room + human reconstruction |
| [WRF-GS](https://arxiv.org/abs/2412.04832) | INFOCOM 2025 | 3D Gaussian Splatting for wireless radiation fields | Gaussian modeling of WiFi propagation |
| [WRF-GS+](https://github.com/wenchaozheng/WRF-GSplus) | 2025 | Deformable 3D Gaussians for dynamic WiFi fields | Dynamic scene (moving humans) |
| [LatentCSI](https://www.tomshardware.com/tech-industry/wi-fi-signals-can-now-create-accurate-images-of-a-room-with-the-help-of-pre-trained-ai-latentcsi-leverages-stable-diffusion-3-to-turn-wi-fi-data-into-a-digital-paintbrush) | 2025 | CSI → latent space → Stable Diffusion 3 room images | WiFi-to-visual room reconstruction |
| [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) | SIGGRAPH 2023 | Real-time radiance field rendering | Core 3DGS technique |

---

## 3. System Architecture

### High-Level Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        WifiSnoop System                             │
│                                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │  ESP32-S3    │  │  ESP32-S3    │  │  ESP32-S3    │  ... (3-6    │
│  │  Node 1      │  │  Node 2      │  │  Node 3      │   nodes)     │
│  │  (TX+RX)     │  │  (RX)        │  │  (RX)        │              │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘              │
│         │  CSI Data (UDP)  │                  │                      │
│         └────────┬─────────┴──────────────────┘                     │
│                  │                                                   │
│         ┌────────▼─────────┐                                        │
│         │  CSI Aggregator   │  (Raspberry Pi / Linux Host)          │
│         │  ┌─────────────┐ │                                        │
│         │  │ Preprocessing│ │  Bandpass filter, phase sanitization  │
│         │  └──────┬──────┘ │                                        │
│         │  ┌──────▼──────┐ │                                        │
│         │  │ CSI Store    │ │  Time-series DB (raw + processed)     │
│         │  └──────┬──────┘ │                                        │
│         └─────────┼────────┘                                        │
│                   │                                                  │
│    ┌──────────────┼──────────────────┐                              │
│    │              │                  │                               │
│    ▼              ▼                  ▼                               │
│ ┌──────────┐ ┌───────────┐ ┌─────────────────┐                     │
│ │ Module A  │ │ Module B  │ │ Module C        │                     │
│ │ Presence  │ │ Pose      │ │ 3D Room Recon   │                     │
│ │ & Motion  │ │ Estimation│ │ + AR Stitching  │                     │
│ │ Detection │ │ (3D Gauss)│ │                 │                     │
│ └─────┬─────┘ └─────┬─────┘ └───────┬─────────┘                    │
│       │              │               │                               │
│       └──────────────┴───────┬───────┘                              │
│                              │                                       │
│                   ┌──────────▼──────────┐                           │
│                   │  Visualization &     │                           │
│                   │  Dashboard           │                           │
│                   │  - Real-time 3D view │                           │
│                   │  - AR overlay        │                           │
│                   │  - Pose skeleton     │                           │
│                   │  - Heatmaps          │                           │
│                   └─────────────────────┘                           │
└─────────────────────────────────────────────────────────────────────┘
```

### Component Breakdown

#### Layer 1: ESP32-S3 Sensor Mesh

```
Node Configuration:
  - 3-6 ESP32-S3 DevKitC boards
  - External IPEX 2.4GHz antennas (critical for directional sensitivity)
  - One node acts as TX (transmitter/beacon) + RX
  - Remaining nodes act as RX (receivers)
  - Broadcast mode: TX sends packets, all RX capture CSI simultaneously

CSI Data Per Frame (per receiver):
  - 64 subcarriers (HT20) or 128 subcarriers (HT40)
  - Amplitude (float32) per subcarrier
  - Phase (float32) per subcarrier
  - RSSI (int8)
  - Noise floor (int8)
  - Timestamp (uint64)
  - Frame = ~1-2 KB per receiver per packet

Sampling Rate:
  - Target: 100 Hz (100 CSI frames/second per receiver)
  - With 3 receivers: 300 spatial CSI snapshots/second
  - With 6 receivers: 600 spatial CSI snapshots/second
```

#### Layer 2: CSI Aggregator (Processing Hub)

```
Hardware: Raspberry Pi 5 (8GB) or Linux workstation
Role: Collect, preprocess, store, and forward CSI data

Pipeline:
  1. UDP listener receives CSI packets from all ESP32-S3 nodes
  2. Time synchronization across nodes (NTP + packet timestamps)
  3. Preprocessing:
     - Amplitude normalization (per-subcarrier, per-device)
     - Phase sanitization (unwrapping + linear phase removal)
     - Hampel filter (outlier removal)
     - Bandpass filtering:
       * 0.1-0.5 Hz → breathing signal
       * 0.8-2.0 Hz → heartbeat signal
       * 1-10 Hz → body motion signal
  4. Feature extraction:
     - Subcarrier variance (motion indicator)
     - PCA components
     - FFT spectral features
     - Temporal sliding windows (200ms - 2s)
  5. Storage: SQLite for raw CSI, Redis for real-time features
```

#### Layer 3A: Module A — Presence & Motion Detection

```
Approach: Threshold + lightweight ML

Algorithm:
  1. Compute Normalized Body Velocity Index (NBVI) from CSI variance
  2. Adaptive threshold via MVS segmentation
  3. States: IDLE | MOTION | STATIC_PRESENCE
  4. Confidence score: 0-100

Output: Binary presence, motion events, zone occupancy
Latency: <50ms
Accuracy target: >95% F1 (presence), >90% F1 (motion)
Reference: ESPectre's proven approach
```

#### Layer 3B: Module B — 3D Gaussian Pose Estimation

This is the core research module. Two-stage pipeline:

**Stage 1: CSI → 3D Point Cloud (CSI2PC Transformer)**

```
Architecture (adapted from CSI2PC paper):
  Input: CSI tensor [N_nodes × N_subcarriers × 2(amp+phase) × T_slices]
    - N_nodes: 3-6 ESP32-S3 receivers
    - N_subcarriers: 64-128 per receiver
    - 2 channels: amplitude + phase
    - T_slices: 10 temporal frames (100ms at 100Hz)

  Processing:
    1. Temporal Conv1D → extract motion patterns
    2. Positional encoding → encode node + subcarrier spatial positions
    3. Transformer Encoder (4 heads, 4 layers) → spatial attention
    4. Transformer Decoder → cross-attention to 3D coordinates

  Output: Point cloud [1200 × 3] (x, y, z coordinates)
    - Distinguishes human body from room structure
    - Resolution: ~1cm RMSE (per CSI2PC results)
    - Inference: ~2.3ms on GPU
```

**Stage 2: Point Cloud → 3D Gaussian Pose Model**

```
Architecture (adapted from DensePose From WiFi + WRF-GS):
  Input: 3D point cloud from Stage 1 + raw CSI features

  Processing:
    1. 3D Gaussian Splatting of human body region:
       - Fit 3D Gaussian primitives to human point cloud
       - Each Gaussian: position (μ), covariance (Σ), opacity (α)
       - Deformable Gaussians for dynamic body movement
    2. Pose skeleton extraction:
       - Map Gaussians to 17 COCO body keypoints
       - Graph Neural Network for skeletal constraints
       - Joint angle estimation from Gaussian spatial distribution
    3. Body surface estimation:
       - UV coordinate mapping to 24 DensePose body regions
       - Surface normal estimation from Gaussian orientations

  Output:
    - 17-joint 3D skeleton (COCO format)
    - 24-region body surface UV map
    - 3D Gaussian cloud representing body shape
    - Posture classification (standing, sitting, lying, etc.)

  Training:
    - Supervised: CSI + camera ground truth (initial training)
    - Self-supervised: contrastive learning (deployment)
    - Domain adaptation: 10-second auto-calibration per new room
```

#### Layer 3C: Module C — 3D Room Reconstruction + AR Stitching

```
Purpose: Build a 3D model of the room using WiFi spatial data +
         optional camera input, then overlay detected humans in AR

Sub-module C1: WiFi-based Room Geometry (No cameras needed)
  Method: WRF-GS approach
  - 3D Gaussian Splatting of wireless radiation field
  - ESP32-S3 nodes at known positions define the spatial reference
  - CSI multipath analysis reveals wall positions, room boundaries
  - Static CSI baseline (empty room calibration) = room structure
  - Output: 3D Gaussian model of room geometry

Sub-module C2: Camera-Assisted AR Stitching (Enhanced accuracy)
  Method: Visual SLAM + 3D Gaussian Splatting
  - Phone/tablet camera scans room (ARKit/ARCore)
  - 3DGS reconstruction of visual scene
  - Register WiFi coordinate system with visual coordinate system
  - Stitch multiple room scans into building-scale model

Sub-module C3: AR Overlay
  - Render detected human poses as 3D skeletons/avatars
  - Overlay on 3D room model
  - Through-wall visualization: show humans behind walls
  - Real-time update at 30 FPS
  - Output: WebGL/Three.js or AR headset compatible
```

---

## 4. Tech Stack

| Layer | Technology | Version | Purpose |
|-------|-----------|---------|---------|
| **Firmware** | ESP-IDF | 5.x | ESP32-S3 CSI extraction |
| **Firmware CSI** | esp-csi | latest | Official CSI toolkit |
| **Transport** | UDP + MQTT | - | CSI streaming + events |
| **Aggregator** | Python | 3.11+ | CSI collection and preprocessing |
| **CSI Parsing** | CSIKit | latest | Multi-format CSI parsing |
| **Signal Processing** | NumPy, SciPy | latest | Filtering, FFT, PCA |
| **ML Framework** | PyTorch | 2.x | Transformer, GNN, training |
| **3D Gaussian Splatting** | gsplat / diff-gaussian-rasterization | latest | 3DGS rendering |
| **Point Cloud** | Open3D | latest | 3D point cloud processing |
| **Pose Estimation** | Custom (DensePose-inspired) | - | CSI → pose pipeline |
| **API** | FastAPI | latest | REST/WebSocket API |
| **Dashboard** | React + Three.js | latest | 3D visualization + AR |
| **3D Rendering** | Three.js + @react-three/fiber | latest | WebGL 3D scenes |
| **AR** | WebXR / AR.js | latest | Browser-based AR overlay |
| **Database** | SQLite + Redis | latest | Storage + real-time cache |
| **Visualization** | Matplotlib, Plotly | latest | Research plots |

---

## 5. Hardware Bill of Materials

| Item | Qty | Unit Cost | Total | Notes |
|------|-----|-----------|-------|-------|
| ESP32-S3-DevKitC-1 | 6 | $8 | $48 | N16R8 variant (16MB flash, 8MB PSRAM) |
| 2.4GHz IPEX antenna | 6 | $2 | $12 | External antenna for better reception |
| IPEX to SMA adapter | 6 | $1 | $6 | Optional, for directional antennas |
| USB-C cables | 6 | $3 | $18 | Power + serial debug |
| Raspberry Pi 5 (8GB) | 1 | $80 | $80 | Processing hub (or use laptop) |
| USB power hub | 1 | $15 | $15 | Power all ESP32s from one source |
| **Total** | | | **~$179** | |

Optional for enhanced accuracy:
| Item | Qty | Cost | Notes |
|------|-----|------|-------|
| GPU workstation (existing) | 1 | - | For training (or use cloud GPU) |
| Tripod mounts | 6 | $5 each | Stable node positioning |
| 5GHz directional antenna | 2 | $15 each | Extended range experiments |

---

## 6. ESP32-S3 Node Placement Strategy

```
Room Layout (Top View):
┌──────────────────────────────────────────┐
│                                          │
│  [N1-TX/RX]                   [N2-RX]   │  N1: Corner, transmitter + receiver
│     ●                            ●       │  N2: Opposite corner
│                                          │
│              ┌─────────┐                 │
│              │  Human  │                 │  Target detection zone
│              │  Zone   │                 │
│              └─────────┘                 │
│                                          │
│     ●                            ●       │  N3: Adjacent corner
│  [N3-RX]                     [N4-RX]     │  N4: Opposite adjacent corner
│                                          │
└──────────────────────────────────────────┘
     ● [N5-RX] (outside wall — through-wall detection)

Optimal placement:
- Nodes at room corners maximize spatial diversity
- 1 TX node broadcasts beacon packets continuously
- 4+ RX nodes capture CSI from different angles
- Each TX-RX pair = one "sensing link"
- 4 receivers = 4 sensing links = 4 spatial perspectives
- Through-wall node tests penetration capability
```

---

## 7. Data Pipeline Detail

### CSI Frame Format (ESP32-S3)

```c
typedef struct {
    uint64_t timestamp;       // microseconds since boot
    uint8_t  mac_src[6];      // TX node MAC
    uint8_t  mac_dst[6];      // RX node MAC
    int8_t   rssi;            // received signal strength
    int8_t   noise_floor;     // noise floor estimate
    uint8_t  channel;         // WiFi channel
    uint8_t  bandwidth;       // 20 or 40 MHz
    uint16_t num_subcarriers; // 64 (HT20) or 128 (HT40)
    int16_t  csi_data[];      // interleaved [I, Q] pairs per subcarrier
                              // amplitude = sqrt(I² + Q²)
                              // phase = atan2(Q, I)
} csi_frame_t;
```

### Data Flow

```
ESP32-S3 (100 Hz) → UDP packet → Aggregator → Preprocessing → Feature Store
                                                                    │
                                   ┌───────────────────────────────┤
                                   │                │               │
                              [Module A]      [Module B]      [Module C]
                              Presence        Pose Est.       Room Recon
                                   │                │               │
                                   └───────┬────────┘               │
                                           │                        │
                                    ┌──────▼───────┐    ┌──────────▼──────┐
                                    │ Pose + Motion │    │ 3D Room Model   │
                                    │ Events        │    │ + Human Overlay │
                                    └──────┬────────┘    └──────────┬──────┘
                                           │                        │
                                    ┌──────▼────────────────────────▼──────┐
                                    │         WebSocket API                 │
                                    │    (FastAPI → React Dashboard)        │
                                    └──────────────────────────────────────┘
```

---

## 8. Training Strategy

### Phase 1: Supervised Training (Lab Setup)

```
Setup:
  - ESP32-S3 mesh in lab room at JNTU
  - Camera system for ground truth (synchronized)
  - Multiple subjects performing activities

Data Collection:
  - CSI from all ESP32 nodes (100 Hz per node)
  - Camera ground truth: 17-joint COCO keypoints (30 fps)
  - Synchronized timestamps

Ground Truth Options:
  1. MediaPipe Pose (free, real-time, 33 landmarks)
  2. OpenPose (open source, 25 body + hands + face)
  3. Azure Kinect (depth-based, most accurate)

Training Data Plan:
  - 10+ subjects, diverse body types
  - Activities: standing, sitting, walking, lying, bending, waving
  - Empty room baseline for each configuration
  - Multiple room setups for generalization
  - Target: 10,000+ labeled CSI-pose pairs
```

### Phase 2: Domain Adaptation

```
Goal: Model works in new rooms without full retraining

Approach (MERIDIAN-inspired):
  1. Gradient reversal layer → learn environment-invariant features
  2. 10-second auto-calibration captures room signature
  3. LoRA fine-tuning adapts to new room with minimal data
  4. Expected: <15% accuracy loss vs. room-specific model
```

### Phase 3: Self-Supervised Refinement

```
Goal: Reduce dependency on camera ground truth

Approach:
  1. Contrastive learning: same pose in different rooms should match
  2. Temporal consistency: poses should be physically plausible over time
  3. Physics constraints: skeleton joint angles within human limits
  4. Pseudo-labels from high-confidence predictions
```

---

## 9. AR Room Reconstruction Pipeline

### Step 1: WiFi-Based Room Geometry

```
Calibration Phase (empty room, ~5 minutes):
  1. ESP32 TX broadcasts from known position
  2. All RX nodes capture CSI simultaneously
  3. Multipath decomposition reveals reflection surfaces (walls, floor, ceiling)
  4. WRF-GS: Fit 3D Gaussians to wireless radiation field
  5. Output: Room boundary point cloud + Gaussian model

How walls are detected:
  - Direct path: TX → RX (known, calibrated out)
  - 1st-order reflections: TX → Wall → RX (strong, reveals wall position)
  - 2nd-order reflections: TX → Wall1 → Wall2 → RX (weaker, refines model)
  - Time-of-flight differences between paths triangulate wall positions
```

### Step 2: Visual SLAM Enhancement (Phone Camera)

```
For higher-fidelity room model:
  1. User walks through room with phone camera
  2. ARCore/ARKit provides camera poses + feature points
  3. 3D Gaussian Splatting creates photorealistic room model
  4. WiFi coordinate system registered to visual coordinate system
  5. Result: Accurate 3D room model with both WiFi and visual data
```

### Step 3: AR Stitching

```
Multi-room stitching:
  1. Each room has its own ESP32 mesh + 3DGS model
  2. Shared ESP32 nodes between adjacent rooms provide spatial links
  3. Visual SLAM (phone camera) provides global registration
  4. Stitch room models into building-scale 3D map

AR Overlay:
  1. Detected human poses rendered as 3D skeletons or avatars
  2. Overlaid on room model in real-time
  3. Through-wall view: Show humans detected behind walls
  4. Heatmap: Visualize CSI signal strength spatially
  5. Render via WebXR (browser) or Unity (headset)
```

---

## 10. Project Phases & Timeline

### Phase 1: Foundation (Weeks 1-3)
**Goal:** ESP32-S3 CSI capture working, data flowing to host

- [ ] 1.1 Set up ESP-IDF development environment
- [ ] 1.2 Flash esp-csi firmware on ESP32-S3 nodes
- [ ] 1.3 Verify CSI data extraction (single TX → single RX)
- [ ] 1.4 Build UDP CSI streaming from ESP32 to host
- [ ] 1.5 Python aggregator: receive, parse, store CSI frames
- [ ] 1.6 Real-time CSI visualization (amplitude + phase heatmaps)
- [ ] 1.7 Multi-node mesh: 1 TX + 3 RX streaming simultaneously

### Phase 2: Presence & Motion (Weeks 3-5)
**Goal:** Reliable binary presence and motion detection

- [ ] 2.1 Implement NBVI variance-based motion detection
- [ ] 2.2 Adaptive threshold calibration (empty room baseline)
- [ ] 2.3 Multi-link fusion (combine data from all RX nodes)
- [ ] 2.4 Basic web dashboard showing presence/motion state
- [ ] 2.5 Benchmark accuracy: precision, recall, F1 score
- [ ] 2.6 Through-wall detection test (node outside room)

### Phase 3: Pose Estimation Model (Weeks 5-10)
**Goal:** CSI → 3D body pose working in controlled lab setting

- [ ] 3.1 Set up camera ground truth system (MediaPipe/OpenPose)
- [ ] 3.2 Build synchronized CSI + camera data collection tool
- [ ] 3.3 Collect training dataset (10+ subjects, 6+ activities)
- [ ] 3.4 Implement CSI2PC Transformer (CSI → 3D point cloud)
- [ ] 3.5 Train and evaluate point cloud generation
- [ ] 3.6 Implement pose extraction from point cloud (GNN)
- [ ] 3.7 Integrate 3D Gaussian body modeling
- [ ] 3.8 End-to-end evaluation: CSI → pose accuracy (MPJPE metric)

### Phase 4: 3D Room Reconstruction (Weeks 8-12)
**Goal:** WiFi-based room geometry + AR overlay

- [ ] 4.1 Implement WRF-GS: Gaussian Splatting of WiFi radiation field
- [ ] 4.2 Empty room calibration → wall detection from multipath
- [ ] 4.3 Camera-based 3DGS room scanning (ARCore/phone)
- [ ] 4.4 Register WiFi coordinate system with camera coordinate system
- [ ] 4.5 AR overlay: render detected poses in 3D room model
- [ ] 4.6 Multi-room stitching proof-of-concept
- [ ] 4.7 WebXR viewer for browser-based AR

### Phase 5: Integration & Paper (Weeks 10-14)
**Goal:** Complete system demo + research paper

- [ ] 5.1 Domain adaptation: test in 3+ different rooms
- [ ] 5.2 Multi-person detection evaluation
- [ ] 5.3 Through-wall pose estimation evaluation
- [ ] 5.4 Complete end-to-end demo: walk into room → see pose in AR
- [ ] 5.5 Performance benchmarks (latency, accuracy, throughput)
- [ ] 5.6 Write research paper for publication
- [ ] 5.7 Prepare demo video and presentation

---

## 11. Repository Structure (Planned)

```
wifisnoop/
├── docs/                          # Documentation
│   ├── due-diligence.md           # Technology research
│   ├── phone-based-approach.md    # ADB alternative approach
│   └── architecture-plan.md       # This document
├── firmware/                      # ESP32-S3 code
│   ├── csi_tx/                    # Transmitter node firmware
│   ├── csi_rx/                    # Receiver node firmware
│   └── common/                    # Shared firmware components
├── aggregator/                    # Python CSI collection
│   ├── collector.py               # UDP CSI receiver
│   ├── preprocessor.py            # Signal processing pipeline
│   ├── storage.py                 # Database interface
│   └── config.py                  # Node configuration
├── models/                        # ML models
│   ├── presence/                  # Module A: presence detection
│   ├── pose/                      # Module B: pose estimation
│   │   ├── csi2pc/                # CSI → 3D point cloud
│   │   ├── gaussian_pose/         # 3D Gaussian body model
│   │   └── skeleton/              # Skeleton extraction (GNN)
│   └── room/                      # Module C: room reconstruction
│       ├── wrf_gs/                # WiFi radiation field 3DGS
│       └── ar_stitch/             # AR stitching pipeline
├── training/                      # Training scripts + data tools
│   ├── data_collection/           # Synchronized CSI + camera capture
│   ├── datasets/                  # Dataset management
│   └── train.py                   # Training entry point
├── api/                           # FastAPI server
│   ├── main.py                    # API entry point
│   ├── routes/                    # REST + WebSocket routes
│   └── schemas/                   # Pydantic models
├── dashboard/                     # React + Three.js frontend
│   ├── src/
│   │   ├── components/
│   │   │   ├── CSIHeatmap.jsx     # Real-time CSI visualization
│   │   │   ├── PoseViewer.jsx     # 3D pose skeleton viewer
│   │   │   ├── RoomModel.jsx      # 3D room reconstruction view
│   │   │   └── AROverlay.jsx      # AR overlay component
│   │   └── App.jsx
│   └── package.json
├── tests/                         # Test suite
├── scripts/                       # Utility scripts
├── requirements.txt               # Python dependencies
├── README.md                      # Project overview
└── LICENSE                        # MIT
```

---

## 12. Key Risks & Mitigations

| Risk | Impact | Probability | Mitigation |
|------|--------|-------------|------------|
| ESP32-S3 CSI quality insufficient for pose | HIGH | MEDIUM | Start with presence detection (proven), incrementally add pose. Use 6 nodes for more spatial diversity. |
| 3D Gaussian modeling too computationally expensive for real-time | MEDIUM | MEDIUM | Reduce Gaussian count, use GPU acceleration, batch processing for non-real-time research |
| Through-wall accuracy too low for practical use | MEDIUM | HIGH | Document actual range/accuracy as research contribution. Thick concrete walls will limit performance. |
| Multi-person ambiguity | HIGH | HIGH | Start with single-person. Multi-person is a known hard problem — contributes to novelty if solved. |
| Training data insufficient | MEDIUM | LOW | Leverage existing datasets (MM-Fi, EHUNAM) + collect own. Data augmentation + domain adaptation. |
| AR stitching drift/misalignment | MEDIUM | MEDIUM | Use ARCore/ARKit for robust visual tracking. WiFi provides coarse alignment, camera provides fine. |

---

## 13. References

### Core Papers
- Geng et al. "DensePose From WiFi" (CMU, 2023) — [arXiv:2301.00250](https://arxiv.org/abs/2301.00250)
- Yan et al. "Person-in-WiFi 3D" (CVPR 2024) — [Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Yan_Person-in-WiFi_3D_End-to-End_Multi-Person_3D_Pose_Estimation_with_Wi-Fi_CVPR_2024_paper.pdf)
- "CSI2PC: Spatio-Temporal 3D Point Clouds from WiFi-CSI" — [arXiv:2410.16303](https://arxiv.org/html/2410.16303v1)
- Zheng et al. "WRF-GS" (INFOCOM 2025) — [GitHub](https://github.com/wenchaozheng/WRF-GS)
- Kerbl et al. "3D Gaussian Splatting" (SIGGRAPH 2023) — [Project](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

### Open Source Implementations
- [WiFi-CSI-Human-Pose-Detection](https://github.com/euaziel/WiFi-CSI-Human-Pose-Detection) — Rust-based pose estimation
- [esp-csi](https://github.com/espressif/esp-csi) — Official Espressif CSI toolkit
- [ESPectre](https://github.com/francescopace/espectre) — Motion detection with Home Assistant
- [CSIKit](https://github.com/Gi-z/CSIKit) — Python CSI processing library
- [WiFi-3D-Fusion](https://github.com/MaliosDark/wifi-3d-fusion) — 3D pose from WiFi + deep learning
- [WRF-GS+](https://github.com/wenchaozheng/WRF-GSplus) — Deformable 3D Gaussians for WiFi

### Datasets
- [MM-Fi Dataset](https://arxiv.org/html/2410.16303v1) — Multi-modal (WiFi + Camera + LiDAR), 40 subjects, 27 actions
- [EHUNAM](https://www.nature.com/articles/s41597-025-06238-4) — People counting + HAR
- [IEEE CSI Dataset](https://ieee-dataport.org/documents/csi-dataset-wifi-based-human-detection) — Presence detection
