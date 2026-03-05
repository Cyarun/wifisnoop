# WifiSnoop - Due Diligence Report

> WiFi Signal-Based Human Detection System
> Date: 2026-03-06

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Technology Overview](#technology-overview)
3. [How WiFi CSI Sensing Works](#how-wifi-csi-sensing-works)
4. [Hardware Options](#hardware-options)
5. [Software & Tools Landscape](#software--tools-landscape)
6. [Existing Open Source Projects](#existing-open-source-projects)
7. [Commercial Market Landscape](#commercial-market-landscape)
8. [Known Limitations & Challenges](#known-limitations--challenges)
9. [Recommended Architecture for WifiSnoop](#recommended-architecture-for-wifisnoop)
10. [Risk Assessment](#risk-assessment)
11. [Next Steps](#next-steps)

---

## Executive Summary

WiFi-based human detection uses **Channel State Information (CSI)** — fine-grained data about how WiFi signals propagate between transmitter and receiver — to detect human presence, movement, and even subtle actions like breathing. When a human body enters the signal path, it alters the CSI in measurable ways.

This is a viable, actively-researched technology with commercial deployments (30M+ homes via Cognitive Systems/Origin Wireless partnerships). For WifiSnoop, we can build a practical human detection system using commodity ESP32 hardware (~$5-10/unit) and open source tooling.

**Key Verdict:** Feasible for presence/motion detection. Challenging but possible for activity recognition. Not yet reliable for multi-person identification in real-world settings.

---

## Technology Overview

### What is CSI?

Channel State Information describes the characteristics of a wireless channel between a transmitter and receiver, including:

- **Signal Amplitude** — strength of the signal per subcarrier
- **Signal Phase** — phase shift across subcarriers
- **Signal Delay** — propagation time
- **Subcarrier Information** — per-subcarrier granularity (up to 256 subcarriers on 802.11n/ac)

Unlike RSSI (Received Signal Strength Indicator), which gives a single aggregate value, CSI provides a rich, multi-dimensional representation of the wireless environment.

### Why It Works for Human Detection

Human bodies are ~60% water, making them strong reflectors/absorbers of 2.4GHz and 5GHz WiFi signals. When a person enters the signal path:

1. **Multipath propagation changes** — signal bounces off the human body creating new paths
2. **Signal attenuation** — body absorbs some energy
3. **Phase shifts** — body movement causes Doppler-like phase changes
4. **Amplitude variations** — subcarrier amplitudes fluctuate with movement

CSI can sense:
- Large movements: walking, running, falling
- Small movements: hand gestures, breathing, heartbeat
- Static presence: subtle body micro-movements

---

## How WiFi CSI Sensing Works

### Signal Processing Pipeline

```
WiFi Transmitter --> [Wireless Channel] --> WiFi Receiver
                         ^                       |
                    Human Body             CSI Extraction
                    (modifies channel)          |
                                          Signal Processing
                                          (filtering, calibration)
                                               |
                                          Feature Extraction
                                          (variance, PCA, wavelets)
                                               |
                                          Classification/Detection
                                          (threshold, ML, DNN)
                                               |
                                          Output: Presence/Motion/Activity
```

### Three Operational Modes (ESP32)

| Mode | Setup | Pros | Cons |
|------|-------|------|------|
| **Router-based** | ESP32 pings router, captures CSI from replies | Simplest setup, uses existing router | Depends on router location and WiFi protocol |
| **Device-to-device** | Two ESP32s exchange packets | Full control, no router dependency | Needs 2 devices per sensing link |
| **Broadcast** | One ESP32 broadcasts, multiple receivers capture | Best coverage, multi-point sensing | Most complex setup |

### Detection Approaches

1. **Threshold-based** — Compute statistical variance of CSI amplitudes; if above threshold = motion detected. Simple, fast, low accuracy for subtle movements.

2. **Machine Learning** — Extract features (mean, variance, FFT, wavelet coefficients) and train classifiers (SVM, Random Forest, CNN). Better accuracy, requires training data.

3. **Deep Learning** — Feed raw or minimally processed CSI into neural networks (CNN, LSTM, Transformer). Highest accuracy in controlled settings, worst generalization.

---

## Hardware Options

### Option A: ESP32 (Recommended for WifiSnoop)

| Aspect | Details |
|--------|---------|
| **Cost** | $3-10 per unit |
| **CSI Support** | Native in ESP-IDF framework |
| **Variants** | ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, ESP32-C6 |
| **Best Picks** | ESP32-S3 (AI instructions, dual-core 240MHz), ESP32-C6 (WiFi 6, low power) |
| **Antenna** | External IPEX antenna recommended over PCB antenna |
| **Framework** | ESP-IDF (C), Arduino, ESPHome (YAML), MicroPython |
| **Subcarriers** | Up to 64 (HT20) or 128 (HT40) on 2.4GHz |

### Option B: Raspberry Pi + Nexmon CSI

| Aspect | Details |
|--------|---------|
| **Cost** | $35-75 per unit |
| **CSI Support** | Via Nexmon firmware patch (Broadcom BCM43455c0) |
| **Models** | RPi 3B+, RPi 4B, Compute Module 4 |
| **Subcarriers** | Up to 256 (80MHz bandwidth on 5GHz) |
| **Advantage** | More processing power, full Linux, Python ecosystem |
| **Disadvantage** | Requires firmware modification, higher cost, more power |

### Option C: Intel Wi-Fi (AX200/AX210) on Linux

| Aspect | Details |
|--------|---------|
| **Cost** | $15-30 for NIC + Linux PC/laptop |
| **CSI Support** | Via modified iwlwifi driver |
| **Subcarriers** | Up to 256 |
| **Advantage** | Highest subcarrier count, powerful processing |
| **Disadvantage** | Not embedded, requires full PC |

### Recommendation

**ESP32-S3 for production sensing nodes** (cheap, low power, native CSI) + **Raspberry Pi or Linux host for processing/coordination** (ML inference, dashboard, data aggregation).

---

## Software & Tools Landscape

### CSI Extraction Tools

| Tool | Platform | Language | Notes |
|------|----------|----------|-------|
| **ESP-CSI** (Espressif) | ESP32 family | C (ESP-IDF) | Official, well-maintained |
| **Nexmon CSI** | Raspberry Pi, Asus RT-AC86U | C/Makefile | Firmware patch, research-grade |
| **picsi** | Raspberry Pi | Python | Installer for Nexmon CSI, simplifies setup |
| **Wi-ESP** | ESP32 | C | CSI extraction tool with serial output |
| **Linux 802.11n CSI Tool** | Intel IWL5300 | C | Original CSI tool, older hardware |

### CSI Processing Libraries

| Library | Language | Features |
|---------|----------|----------|
| **CSIKit** | Python 3.8+ | Parses Atheros, Intel, Nexmon, ESP32, PicoScenes formats. Numpy-based. |
| **esp-csi visualization** | Python | Real-time CSI plotting for ESP32 |
| **SenseFi** | Python/PyTorch | WiFi sensing benchmark with multiple DNN models |

### Integration Frameworks

| Framework | Use Case |
|-----------|----------|
| **ESPHome** | Home Assistant integration, YAML config, auto-discovery |
| **MQTT** | Lightweight pub/sub for sensor data transport |
| **RainMaker** (Espressif) | Cloud platform for ESP32 data reporting |

---

## Existing Open Source Projects

### Tier 1: Production-Ready / Well-Maintained

| Project | Description | Stars | Status |
|---------|-------------|-------|--------|
| [esp-csi](https://github.com/espressif/esp-csi) | Official Espressif CSI toolkit | High | Active, officially maintained |
| [ESPectre](https://github.com/francescopace/espectre) | Motion detection with Home Assistant integration | Growing | Active, ESPHome-based |

**ESPectre** is particularly notable:
- Cost: ~10 EUR per sensor node
- F1 score: >96% (threshold-based), 97-100% (ML-based)
- Features: auto-calibration (NBVI algorithm), adaptive thresholding, Hampel filtering, MVS segmentation
- Integration: Native Home Assistant discovery
- Privacy: No cameras, no microphones, no wearables

### Tier 2: Research / Reference Implementations

| Project | Description |
|---------|-------------|
| [WiFi-DensePose (RuView)](https://github.com/ruvnet/wifi-densepose) | WiFi-to-pose estimation, vital signs monitoring |
| [WiFi-CSI-Human-Pose-Detection](https://github.com/euaziel/WiFi-CSI-Human-Pose-Detection) | Pose estimation through walls |
| [WiFi-3D-Fusion](https://github.com/MaliosDark/wifi-3d-fusion) | 3D pose from WiFi CSI + deep learning |
| [WIFI_CSI_based_HAR](https://github.com/Retsediv/WIFI_CSI_based_HAR) | Activity recognition with CSI |
| [presence_detection_cnn](https://github.com/bigtreeyanger/presence_detection_cnn) | CNN-based presence detection |

### Tier 3: Curated Resources

| Resource | Description |
|----------|-------------|
| [Awesome-WiFi-CSI-Sensing](https://github.com/NTUMARS/Awesome-WiFi-CSI-Sensing) | Curated paper list and resources |
| [IEEE CSI Dataset](https://ieee-dataport.org/documents/csi-dataset-wifi-based-human-detection) | Public dataset for benchmarking |
| [EHUNAM Dataset](https://www.nature.com/articles/s41597-025-06238-4) | People counting + HAR dataset |

---

## Commercial Market Landscape

### Key Players

| Company | Product | Deployment |
|---------|---------|------------|
| **Cognitive Systems** | WiFi Motion | 160+ ISP partners, Amazon smart plug integration, 30M+ homes |
| **Origin Wireless** | Origin AI Sensing / TRUSHIELD | Verizon Fios routers, mesh WiFi systems |
| **Linksys** | Aware (subscription feature) | First commercial WiFi sensing product (2019) |

### Market Validation

- **30M+ homes** already have WiFi sensing capability
- Major ISPs embedding it in standard router firmware
- Moving from homes to enterprise: offices, hospitality, multi-dwelling units
- Subscription-based revenue model ($3-5/month for premium sensing)

### What This Means for WifiSnoop

The commercial market validates the technology. Our opportunity is in the **open-source, self-hosted, privacy-first** segment — users who don't want cloud-dependent, subscription-based sensing from their ISP.

---

## Known Limitations & Challenges

### Critical Challenges

| Challenge | Severity | Mitigation |
|-----------|----------|------------|
| **Environmental sensitivity** | HIGH | Models trained in one room don't generalize to another. Requires per-environment calibration. |
| **Hardware heterogeneity** | HIGH | Different chipsets/antennas produce different CSI. Need device-specific calibration. |
| **Multi-person detection** | HIGH | Distinguishing individuals in multi-person settings is an open research problem. |
| **Temporal drift** | MEDIUM | CSI baselines shift over time (temperature, humidity, furniture moves). Need periodic recalibration. |
| **WiFi interference** | MEDIUM | Intensive sensing can degrade WiFi communication; communication traffic can undermine sensing accuracy. |
| **Through-wall attenuation** | MEDIUM | Walls reduce signal. Thick/metal walls may block detection entirely. |

### Technical Constraints

- **Phase information unreliable** — Phase wrapping and hardware distortions make phase-based methods fragile
- **No standard CSI API** — Each chipset has its own CSI format and extraction method
- **Bandwidth vs. resolution tradeoff** — More subcarriers = better sensing but requires wider channel bandwidth
- **Power consumption** — Continuous CSI extraction on ESP32 draws more power than typical IoT sensors (~150-300mW active)
- **Training data requirements** — ML/DL approaches need substantial labeled data per environment

### What Works Reliably Today

| Capability | Reliability | Notes |
|------------|-------------|-------|
| Binary presence/absence | HIGH | Detectable with simple threshold methods |
| Motion detection | HIGH | Walking, large body movements |
| Room-level occupancy | MEDIUM | Works with calibration |
| Activity recognition | LOW-MEDIUM | Only in controlled/trained environments |
| Breathing/vital signs | LOW | Requires very controlled conditions |
| Person identification | VERY LOW | Open research problem |
| Person counting (>2) | LOW | Unreliable with current methods |

---

## Recommended Architecture for WifiSnoop

### System Architecture

```
+------------------+     +------------------+     +------------------+
|   ESP32-S3       |     |   ESP32-S3       |     |   ESP32-S3       |
|   Sensor Node    |     |   Sensor Node    |     |   Sensor Node    |
|   (CSI capture)  |     |   (CSI capture)  |     |   (CSI capture)  |
+--------+---------+     +--------+---------+     +--------+---------+
         |                         |                         |
         |        WiFi / MQTT / UDP                          |
         +--------------------+----+-------------------------+
                              |
                    +---------v----------+
                    |   Processing Hub   |
                    |   (RPi / Linux)    |
                    |                    |
                    |  - CSI aggregation |
                    |  - ML inference    |
                    |  - Zone detection  |
                    |  - API server      |
                    +---------+----------+
                              |
                    +---------v----------+
                    |    Dashboard /     |
                    |    Web UI          |
                    |    (React)         |
                    +--------------------+
```

### Proposed Tech Stack

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| **Sensor Firmware** | ESP-IDF (C) on ESP32-S3 | Native CSI support, best performance |
| **Data Transport** | MQTT (Mosquitto) | Lightweight, pub/sub, widely supported |
| **Processing Hub** | Python 3.11+ on RPi/Linux | CSIKit, numpy, scikit-learn, PyTorch |
| **API Server** | FastAPI (Python) | Async, fast, auto-docs |
| **Dashboard** | React + TailwindCSS | Per your standards |
| **Database** | SQLite (local) / PostgreSQL (production) | Time-series CSI data + events |
| **Home Automation** | MQTT + Home Assistant (optional) | Existing ecosystem compatibility |

### MVP Feature Set (Phase 1)

1. Single-room binary presence detection (occupied / empty)
2. Motion detection with confidence score
3. Real-time web dashboard
4. MQTT event publishing
5. Configurable sensitivity thresholds
6. Auto-calibration on startup

---

## Risk Assessment

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| CSI extraction doesn't work on target hardware | LOW | HIGH | Use ESP32-S3 with official esp-csi, well-documented |
| Detection accuracy below useful threshold | MEDIUM | HIGH | Start with binary presence (most reliable), iterate |
| Environmental calibration too complex for users | MEDIUM | MEDIUM | Auto-calibration algorithm (like ESPectre's NBVI) |
| WiFi interference in dense environments | MEDIUM | MEDIUM | Use dedicated sensing channel, broadcast mode |
| Scope creep into activity recognition too early | HIGH | MEDIUM | Strict MVP: presence + motion only |
| Privacy concerns from users | LOW | MEDIUM | All processing local, no cloud, no cameras |

---

## Next Steps

### Immediate (Week 1-2)
1. Order hardware: 2x ESP32-S3 dev boards + external antennas
2. Set up ESP-IDF development environment
3. Flash esp-csi example firmware, verify CSI data extraction
4. Build basic CSI data collection and visualization pipeline

### Short-term (Week 3-4)
5. Implement threshold-based presence detection algorithm
6. Build MQTT data pipeline (ESP32 -> broker -> Python processor)
7. Create basic web dashboard for real-time CSI visualization
8. Benchmark detection accuracy in a single room

### Medium-term (Week 5-8)
9. Implement auto-calibration algorithm
10. Add ML-based detection (train simple model on collected data)
11. Multi-zone support (multiple sensor nodes)
12. Home Assistant integration via MQTT

---

## References & Key Resources

### Research Papers
- [Enhanced Human Activity Recognition Using Wi-Fi Sensing (2025)](https://www.mdpi.com/1424-8220/25/4/1038)
- [EHUNAM WiFi CSI Dataset (2025)](https://www.nature.com/articles/s41597-025-06238-4)
- [Exposing the CSI: Capabilities and Limitations](https://arxiv.org/abs/2302.00992)
- [WiFi Sensing Survey - ACM Computing Surveys](https://dl.acm.org/doi/10.1145/3705893)
- [Scaling WiFi Sensing to Millions of Devices](https://arxiv.org/html/2506.04322)
- [Time Matters: Temporal Generalization in CSI Sensing](https://www.sciencedirect.com/science/article/pii/S2542660525001489)

### Open Source Projects
- [Espressif ESP-CSI](https://github.com/espressif/esp-csi)
- [ESPectre](https://github.com/francescopace/espectre)
- [CSIKit](https://github.com/Gi-z/CSIKit)
- [Nexmon CSI](https://github.com/seemoo-lab/nexmon_csi)
- [Awesome WiFi CSI Sensing](https://github.com/NTUMARS/Awesome-WiFi-CSI-Sensing)

### Commercial References
- [Cognitive Systems - WiFi Motion](https://www.cognitivesystems.com/wifi-motion/)
- [Origin Wireless - WiFi Sensing](https://www.originwirelessai.com/wifi-sensing/)
- [MIT Technology Review - WiFi Sensing](https://www.technologyreview.com/2024/02/27/1088154/wifi-sensing-tracking-movements/)

### Tutorials & Guides
- [ESP-CSI DIY Human Presence Detection (Hackster.io)](https://www.hackster.io/limengdu0117/esp-csi-diy-wifi-human-presence-detection-f80508)
- [Espressif ESP-CSI Documentation](https://docs.espressif.com/projects/esp-techpedia/en/latest/esp-friends/solution-introduction/esp-csi/esp-csi-solution.html)
- [Seeing Through Walls with WiFi - RPi CM4 Guide](https://blog.chafni.com/seeing-through-walls-with-wifi-how-to-extract-wifi-csi-data-with-a-rpi-compute-module-4-ec36c7d0c1da)
