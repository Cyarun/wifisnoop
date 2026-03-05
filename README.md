# WifiSnoop

WiFi signal-based human detection system using Android phones and ADB.

## Overview

WifiSnoop detects human presence and motion by analyzing WiFi signal fluctuations captured from Android phones via ADB. When a person moves through or stands in a WiFi signal path, the signal strength (RSSI) changes in measurable ways — WifiSnoop captures and analyzes these changes in real-time.

## How It Works

1. An Android phone connected to WiFi acts as the sensor
2. A host machine (Mac/Linux) collects WiFi signal data via ADB
3. Signal processing algorithms detect presence and motion
4. Results are displayed on a real-time dashboard

## Key Features (Planned)

- No additional hardware needed — uses existing Android phones
- No root required for basic RSSI-based detection
- Real-time motion and presence detection
- Multi-AP signal fingerprinting for improved accuracy
- Privacy-first: no cameras, no microphones, all processing local
- Web-based dashboard for monitoring

## Documentation

- [Due Diligence Report](docs/due-diligence.md) — Technology research, market analysis, and feasibility study
- [Phone-Based Approach](docs/phone-based-approach.md) — ADB-based data collection strategy and implementation plan

## Tech Stack

- **Data Collection:** Python + ADB
- **Signal Processing:** NumPy, SciPy
- **ML Pipeline:** scikit-learn, PyTorch (optional)
- **API Server:** FastAPI
- **Dashboard:** React + TailwindCSS
- **Database:** SQLite (local) / PostgreSQL (production)

## Status

Research phase — see documentation for details.

## License

MIT
