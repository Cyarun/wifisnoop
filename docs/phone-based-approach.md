# WifiSnoop - Phone-Based Approach (ADB)

> Addendum to due-diligence.md
> Date: 2026-03-06

## Why Phone Instead of ESP32?

- No additional hardware purchase needed — use existing Android phones
- Phones have better WiFi chipsets (multiple antennas, wider bandwidth)
- Full Linux/Android userspace for on-device processing
- ADB provides programmatic access to WiFi data from a host machine
- Easier to prototype and iterate vs. flashing firmware on microcontrollers

---

## What Data Can We Extract via ADB?

### 1. RSSI (Signal Strength) — No Root Required

```bash
# Single reading
adb shell dumpsys wifi | grep -i rssi

# Continuous monitoring (every 100ms via script)
adb shell dumpsys wifi | grep "mWifiInfo"
# Output includes: RSSI, Link speed, Frequency, BSSID, etc.

# WiFi scan results (all visible APs)
adb shell dumpsys wifi | grep "ScanResult"
```

**What you get:** RSSI per connected AP, link speed, frequency, noise floor estimate.
**Limitation:** Single aggregate value per AP, not per-subcarrier. Lower resolution than CSI.

### 2. WiFi Scan Results — No Root Required

```bash
# Trigger a scan and get results
adb shell cmd wifi start-scan
adb shell cmd wifi list-scan-results
```

**What you get:** BSSID, SSID, frequency, RSSI, channel width, capabilities for all visible APs.
**Use case:** Multi-AP RSSI fingerprinting for presence detection.

### 3. WiFi RTT (Round-Trip Time) — No Root, Android 9+

```bash
# Via Android WifiRttManager API (needs app, not direct ADB)
# But RTT results can be logged and pulled via ADB
adb logcat -s WifiRtt
```

**What you get:** Fine time measurements (FTM) to RTT-capable APs. Sub-meter distance estimation.
**Limitation:** Requires WiFi RTT-capable router (802.11mc).

### 4. CSI (Channel State Information) — Root Required

Using **Nexmon** firmware patch on phones with Broadcom WiFi chips:

| Phone | WiFi Chip | Nexmon Support |
|-------|-----------|----------------|
| Nexus 5 | BCM4339 | Full support, 256 subcarriers on 80MHz |
| Nexus 6P | BCM4358 | Supported |
| Samsung Galaxy S5 | BCM4354 | Partial |

```bash
# With Nexmon installed on rooted phone:
adb shell nexutil -Ik55 -s500 -b -l34  # Configure CSI extraction
adb shell tcpdump -i wlan0 -w /sdcard/csi_capture.pcap
adb pull /sdcard/csi_capture.pcap
```

**What you get:** Full CSI data — amplitude and phase per subcarrier.
**Limitation:** Only Broadcom chipsets, requires root, limited phone models.

---

## Practical Approach: RSSI-Based Detection (No Root)

Since most modern Android phones use Qualcomm WiFi chips (no Nexmon support), the practical path is **RSSI-based detection via ADB** — no root required.

### How RSSI-Based Human Detection Works

```
Router ----[WiFi Signal]----> Phone
                ^
           Human body
           absorbs/reflects
           signal energy
                |
           RSSI drops/fluctuates
                |
           Detect variance pattern
```

When a person moves between the router and phone, or near the signal path:
- RSSI drops by 2-10 dBm depending on distance and body orientation
- Movement causes rapid RSSI fluctuations (variance increases)
- Static presence causes subtle but detectable baseline shift

### Detection Algorithm

```
1. Collect RSSI samples at high rate (10-50 Hz)
2. Compute sliding window statistics:
   - Mean (baseline)
   - Variance (motion indicator)
   - Rate of change (movement speed indicator)
3. Apply threshold:
   - High variance = motion detected
   - Baseline shift = static presence
   - Low variance + stable baseline = empty
```

### Multi-AP RSSI Fingerprinting

For better accuracy, monitor RSSI from **multiple APs simultaneously**:

```bash
# Get RSSI from all visible APs
adb shell cmd wifi list-scan-results
```

Each AP provides an independent signal path. A human body affects some paths but not others, creating a spatial signature. This is more robust than single-AP RSSI.

---

## ADB Data Collection Pipeline

### Architecture

```
+------------------+          ADB (USB/WiFi)         +------------------+
|   Android Phone  | <-----------------------------> |   Host Machine   |
|                  |                                  |   (Mac/Linux)    |
|  - WiFi Radio    |    RSSI, Scan Results,           |                  |
|  - Connected     |    RTT, Link Stats               |  - Python Script |
|    to WiFi       |                                  |  - Data Store    |
|                  |                                  |  - ML Pipeline   |
|  (no app needed  |                                  |  - Dashboard     |
|   for basic RSSI)|                                  |                  |
+------------------+                                  +------------------+
```

### Data Collection Script (Conceptual)

```python
# wifisnoop/collector.py (conceptual)
import subprocess
import time
import json

def get_rssi():
    '''Get current RSSI via ADB dumpsys'''
    result = subprocess.run(
        ['adb', 'shell', 'dumpsys', 'wifi'],
        capture_output=True, text=True
    )
    # Parse RSSI from output
    for line in result.stdout.split('\n'):
        if 'RSSI' in line:
            # Extract numeric RSSI value
            pass
    return rssi_value

def get_scan_results():
    '''Get all visible AP signal strengths'''
    result = subprocess.run(
        ['adb', 'shell', 'cmd', 'wifi', 'list-scan-results'],
        capture_output=True, text=True
    )
    # Parse AP list with RSSI values
    return aps

def collect_continuous(interval_ms=100):
    '''Continuous RSSI collection loop'''
    while True:
        timestamp = time.time()
        rssi = get_rssi()
        scans = get_scan_results()
        # Store data point
        yield {'timestamp': timestamp, 'rssi': rssi, 'scans': scans}
        time.sleep(interval_ms / 1000)
```

---

## Comparison: Phone (ADB) vs ESP32

| Aspect | Phone + ADB | ESP32 |
|--------|------------|-------|
| **Cost** | $0 (use existing phone) | $5-10 per unit |
| **Data Type** | RSSI (aggregate) | CSI (per-subcarrier) |
| **Resolution** | 1 value per AP | 64-128 subcarrier values |
| **Root Required** | No (RSSI), Yes (CSI) | No |
| **Setup Complexity** | Low (just ADB) | Medium (flash firmware) |
| **Detection Accuracy** | Lower (RSSI only) | Higher (CSI) |
| **Sampling Rate** | 5-20 Hz realistic via ADB | 100+ Hz possible |
| **Power** | Phone battery (hours) | USB powered (always on) |
| **Deployment** | Quick prototype | Production-ready |
| **Multi-point** | Need multiple phones | Cheap to deploy many |

### Verdict

**Phone + ADB is ideal for rapid prototyping and proof-of-concept.** Once we validate the approach works, we can optionally move to ESP32 for production deployment with better CSI data. The detection algorithms (threshold, ML) transfer between RSSI and CSI — the processing pipeline stays the same.

---

## Enhanced Phone Capabilities

### Using a Companion Android App

For higher-rate data collection without ADB polling overhead, we can build a lightweight Android app that:

1. Continuously monitors WiFi RSSI at high frequency (50Hz+)
2. Runs WiFi scans in background
3. Streams data over USB serial or local socket to host
4. Collects WiFi RTT measurements (if router supports 802.11mc)
5. Logs all data to file for later analysis

This removes the ADB polling bottleneck and gives us much higher quality data.

### Rooted Phone Options

If a rooted phone with Broadcom chip is available:
- Full CSI extraction via Nexmon (256 subcarriers)
- Same data quality as dedicated hardware
- Best of both worlds: phone convenience + CSI resolution

---

## Recommended Implementation Path

### Phase 1: Validate with RSSI (Week 1-2)
1. Python script to collect RSSI via ADB at ~10Hz
2. Implement basic variance-based motion detection
3. Test in single room: empty vs. occupied vs. motion
4. Measure detection accuracy and latency

### Phase 2: Multi-AP Enhancement (Week 2-3)
5. Extend to monitor multiple AP signals simultaneously
6. Implement spatial fingerprinting algorithm
7. Build basic real-time dashboard
8. Compare accuracy: single-AP vs multi-AP

### Phase 3: ML-Based Detection (Week 3-4)
9. Collect labeled training data (empty, static presence, motion)
10. Train lightweight classifier (Random Forest / small neural net)
11. Evaluate vs. threshold-based approach
12. Optimize for real-time inference

### Phase 4: Production Path Decision (Week 5)
13. Evaluate: Is RSSI accuracy sufficient for target use case?
14. If yes: Build Android companion app for production
15. If no: Pivot to ESP32 with CSI (hardware is cheap)

---

## Key ADB Commands Reference

```bash
# Check phone connected
adb devices

# WiFi connection info (RSSI, link speed, frequency)
adb shell dumpsys wifi | grep mWifiInfo

# All visible APs with signal strength
adb shell cmd wifi list-scan-results

# Trigger new WiFi scan
adb shell cmd wifi start-scan

# WiFi link layer stats
adb shell dumpsys wifi | grep "Link layer stats"

# Enable WiFi verbose logging
adb shell cmd wifi set-verbose-logging enabled

# WiFi RTT results (from logcat)
adb logcat -s WifiRtt

# Network stats
adb shell dumpsys connectivity

# Connect ADB over WiFi (for wireless data collection)
adb tcpip 5555
adb connect <phone-ip>:5555
```

---

## References

- [Android WiFi Debug Commands](https://source.android.com/docs/core/connect/wifi-debug)
- [Nexmon CSI (Broadcom chips)](https://github.com/seemoo-lab/nexmon_csi)
- [Nexmon CSI on Nexus 5](https://github.com/seemoo-lab/mobisys2018_nexmon_channel_state_information_extractor)
- [WifiRttScanX (RTT measurements)](https://people.csail.mit.edu/bkph/WifiRttScanX)
- [CSIKit Python Library](https://github.com/Gi-z/CSIKit)
- [Gesture Recognition via Smartphone CSI + Nexmon](https://pmc.ncbi.nlm.nih.gov/articles/PMC7795398/)
